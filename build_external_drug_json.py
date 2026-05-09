import duckdb
import os
import json
import pandas as pd

# Environment & Configuration
DB_MEMORY_LIMIT = '8GB'
# Priority: Check ./omop_data (user specified) then ./omop_synthea (system detected)
OMOP_DATA_DIRS = ['./omop_data', './omop_synthea']
# Priority: Check XLSX first, then CSV
INPUT_FILES = [
    'annotated_unique_drugs_ATC260224.xlsx',
    'INPUT/annotated_unique_drugs_ATC260224.xlsx',
    'chinese_drug_atc.csv'
    ,'INPUT/chinese_drug_atc.csv'
]
OUTPUT_DIR = 'dictionaries'
OUTPUT_FILE = 'external_drug_cn.json'

def get_omop_dir():
    """Detect valid OMOP directory containing concept and concept_relationship subdirs."""
    for d in OMOP_DATA_DIRS:
        if os.path.exists(d) and os.path.isdir(d):
            concept_path = os.path.join(d, 'concept')
            rel_path = os.path.join(d, 'concept_relationship')
            if os.path.exists(concept_path) and os.path.exists(rel_path):
                return d
    return None

def get_input_file():
    """Detect available input file (Excel or CSV)."""
    for f in INPUT_FILES:
        if os.path.exists(f):
            return f
    return None

def main():
    print("🚀 Starting Drug Mapping Pipeline (DuckDB In-Memory)...")
    
    # 1. Initialize DuckDB
    try:
        con = duckdb.connect(database=':memory:')
        con.execute(f"PRAGMA memory_limit='{DB_MEMORY_LIMIT}';")
        print(f"✅ DuckDB initialized (Memory Limit: {DB_MEMORY_LIMIT})")
    except Exception as e:
        print(f"❌ DuckDB initialization failed: {e}")
        return

    # 2. Find and Register OMOP Data
    omop_dir = get_omop_dir()
    if not omop_dir:
        print(f"❌ Error: Could not find valid OMOP data directory in {OMOP_DATA_DIRS}")
        print("   Expecting 'concept' and 'concept_relationship' subdirectories.")
        return

    print(f"📂 Using OMOP data from: {omop_dir}")
    
    # Register views using glob patterns for parquet files
    try:
        # v_concept: OMOP Concepts
        con.execute(f"CREATE OR REPLACE VIEW v_concept AS SELECT * FROM read_parquet('{os.path.join(omop_dir, 'concept/*.parquet')}');")
        # v_rel: OMOP Concept Relationships
        con.execute(f"CREATE OR REPLACE VIEW v_rel AS SELECT * FROM read_parquet('{os.path.join(omop_dir, 'concept_relationship/*.parquet')}');")
        print("✅ OMOP Views (v_concept, v_rel) registered successfully.")
    except Exception as e:
        print(f"❌ Error registering views: {e}")
        return

    # 3. Load Input File
    input_file = get_input_file()
    if not input_file:
        print(f"❌ Error: No valid input file found. Checked: {INPUT_FILES}")
        return
        
    print(f"📂 Loading input file: {input_file}")
    
    try:
        if input_file.endswith('.xlsx'):
            # Load Excel via pandas then to DuckDB
            # Requires openpyxl installed
            df_input = pd.read_excel(input_file)
            con.execute("CREATE OR REPLACE TABLE ext_drugs AS SELECT * FROM df_input;")
        else:
            # Load CSV directly into DuckDB table
            con.execute(f"CREATE OR REPLACE TABLE ext_drugs AS SELECT * FROM read_csv_auto('{input_file}');")
            
        print(f"✅ Loaded {input_file} into 'ext_drugs' table.")
    except Exception as e:
        print(f"❌ Error loading input file: {e}")
        return

    # 4. Core SQL Logic (Penetration & Fallback)
    print("🔄 Executing Core SQL Logic (ATC -> Ingredient Penetration)...")
    
    # Logic:
    # 1. Start from ext_drugs (ATC Code)
    # 2. Join v_concept (Vocabulary='ATC') to get ATC Concept ID
    # 3. Join v_rel ('Maps to') to get Standard Concept ID
    # 4. Join v_concept again to ensure target is Standard Drug
    # 5. Fallback: If no mapping found, use INN Name and Custom ID
    
    sql = """
    SELECT DISTINCT
        d."药物成分名" AS cn_drug_name,
        d."药物商品名" AS drug_brand_name,
        d."药物化学分类(ATC分类4级)" AS atc_level4_category,
        d."DILI风险标注" AS dili_risk_label,
        d."药物种类" AS drug_type,
        d."ATC编号" AS atc_code,
        d."INN英文通用名" AS inn_generic_name_en,
        d."中成药标注" AS tcm_patent_drug_flag,
        
        -- Concept ID: Standard OMOP ID or Custom Fallback
        CASE 
            WHEN c_std.concept_id IS NOT NULL THEN CAST(c_std.concept_id AS VARCHAR)
            ELSE 'CUSTOM_' || d."ATC编号"
        END AS concept_id,
        
        -- Concept Name: Standard OMOP Name or INN Fallback
        CASE 
            WHEN c_std.concept_name IS NOT NULL THEN c_std.concept_name
            ELSE d."INN英文通用名"
        END AS concept_name_en,
        
        'Drug' AS domain_id,
        
        -- Internal flag for statistics
        CASE 
            WHEN c_std.concept_id IS NOT NULL THEN 1
            ELSE 0
        END AS is_omop_mapped
        
    FROM ext_drugs d
    -- First Hop: Match ATC Code in Concept Table
    LEFT JOIN v_concept c_atc 
        ON d."ATC编号" = c_atc.concept_code 
        AND c_atc.vocabulary_id = 'ATC'
        
    -- Second Hop: 'Maps to' Relationship to Standard Concept
    LEFT JOIN v_rel r 
        ON c_atc.concept_id = r.concept_id_1 
        AND r.relationship_id = 'Maps to'
        
    -- Third Hop: Validate Target is Standard Drug Concept
    LEFT JOIN v_concept c_std 
        ON r.concept_id_2 = c_std.concept_id 
        AND c_std.standard_concept = 'S' 
        AND c_std.domain_id = 'Drug'
        
    WHERE d."药物成分名" IS NOT NULL
    """
    
    try:
        df = con.execute(sql).df()
    except Exception as e:
        print(f"❌ SQL Execution failed: {e}")
        return
    
    # 5. Process Results and Export
    records = df.to_dict(orient='records')
    
    # Calculate Statistics
    total_count = len(records)
    mapped_count = sum(1 for r in records if r['is_omop_mapped'] == 1)
    fallback_count = total_count - mapped_count
    
    # Clean output (remove internal stats flag)
    final_output = []
    for r in records:
        # Remove helper column
        entry = {k: v for k, v in r.items() if k != 'is_omop_mapped'}
        final_output.append(entry)
        
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
    
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_output, f, ensure_ascii=False, indent=2)
        
        print("\n" + "="*40)
        print(f"🎉 Processing Complete!")
        print(f"📊 Statistics:")
        print(f"   - Total Drugs Input:      {total_count}")
        print(f"   - OMOP Mapped (Success):  {mapped_count}")
        print(f"   - INN Fallback (Custom):  {fallback_count}")
        print(f"📁 Output saved to: {output_path}")
        print("="*40)
        
    except Exception as e:
        print(f"❌ Error saving JSON: {e}")

if __name__ == "__main__":
    main()
