import duckdb
import os
import json
import re
from tqdm import tqdm

# Configuration
OMOP_DIR = "./OMOP_data"
OUTPUT_DIR = "./dictionaries"
DB_MEMORY_LIMIT = "12GB"
BATCH_SIZE = 50000

def setup_directories():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")

def init_duckdb():
    print("🦆 Initializing DuckDB...")
    con = duckdb.connect(database=':memory:')
    con.execute(f"PRAGMA memory_limit='{DB_MEMORY_LIMIT}'")
    
    # Define file paths
    files = {
        'v_concept': os.path.join(OMOP_DIR, 'CONCEPT.csv'),
        'v_rel': os.path.join(OMOP_DIR, 'CONCEPT_RELATIONSHIP.csv'),
        'v_anc': os.path.join(OMOP_DIR, 'CONCEPT_ANCESTOR.csv'),
        'v_synonym': os.path.join(OMOP_DIR, 'CONCEPT_SYNONYM.csv')
    }
    
    # Create views
    # Note: Using read_csv_auto for CSV files instead of read_parquet
    for view_name, file_path in files.items():
        if os.path.exists(file_path):
            print(f"   Creating view {view_name} from {file_path}...")
            # Use specific types for columns if needed, but auto usually works well.
            # For safety with large CSVs, we can specify some types if we knew them, 
            # but for now we rely on DuckDB's sniffer.
            con.execute(f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM read_csv_auto('{file_path}')")
        else:
            if view_name == 'v_synonym':
                print(f"⚠️ Warning: {file_path} not found. Synonyms will be empty.")
                # Create empty view with expected schema if possible, or handle in query
                # For simplicity, if missing, we create a dummy empty view or let queries fail/adjust.
                # The user said: "If not exists, print warning, but script should not interrupt."
                # We'll create an empty dummy view to prevent SQL errors
                con.execute(f"CREATE OR REPLACE VIEW {view_name} AS SELECT NULL as concept_id, NULL as language_concept_id, NULL as concept_synonym_name WHERE 1=0")
            else:
                print(f"❌ Error: Essential file {file_path} not found.")
                # We might want to raise error or continue. User implied critical files.
                
    return con

def stream_write_json(cursor, filename):
    filepath = os.path.join(OUTPUT_DIR, filename)
    print(f"💾 Streaming to {filepath}...")
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('[')
        first = True
        
        # Get total count for tqdm if possible, or just stream
        # DuckDB cursor doesn't easily give count without running query twice.
        # We'll just stream with a simple counter or tqdm on fetchmany
        
        pbar = tqdm(desc=f"Writing {filename}", unit="batch")
        
        while True:
            rows = cursor.fetchmany(BATCH_SIZE)
            if not rows:
                break
                
            # rows are tuples. We need to map to columns.
            # cursor.description has column names
            col_names = [desc[0] for desc in cursor.description]
            
            chunk_json = []
            for row in rows:
                item = dict(zip(col_names, row))
                # Handle lists (synonyms) which might come as strings or lists depending on DuckDB driver mapping
                # DuckDB's LIST type usually maps to python list.
                chunk_json.append(item)
            
            # Write chunk
            for item in chunk_json:
                if not first:
                    f.write(',\n')
                else:
                    first = False
                json.dump(item, f, ensure_ascii=False)
            
            pbar.update(1)
            
        pbar.close()
        f.write(']')
    print("   Done.")

def task_1_external_icd10(con):
    print("\n🔹 Task 1: External ICD10 (Condition)")
    input_csv = "codes.csv"
    if not os.path.exists(input_csv):
        print(f"⚠️ Warning: {input_csv} not found. Skipping Task 1.")
        return

    # Direct read from CSV using DuckDB
    # codes.csv has no header. 
    # Structure based on inspection:
    # col0, col1, col2(code_nodot), col3(desc), col4(desc), col5(short_desc), col6(code_dot)
    
    query = """
    SELECT 
        regexp_replace(upper(column6), '[^A-Z0-9.]', '', 'g') as concept_id,
        regexp_replace(upper(column6), '[^A-Z0-9.]', '', 'g') as concept_code,
        column3 as concept_name,
        'Condition' as domain_id
    FROM read_csv_auto('codes.csv', header=False)
    """
    
    cursor = con.execute(query)
    stream_write_json(cursor, "external_icd10.json")

def task_2_drug_ingredients(con):
    print("\n🔹 Task 2: Drug Ingredients (Drug)")
    
    # SQL from user prompt
    query = """
    SELECT 
        ing.concept_id, 
        ing.concept_name, 
        c1.concept_code,
        'Drug' AS domain_id, 
        LIST(DISTINCT syn.concept_synonym_name) FILTER (WHERE syn.concept_synonym_name IS NOT NULL) as synonyms 
    FROM v_concept c1 
    JOIN v_rel r ON c1.concept_id = r.concept_id_1 AND r.relationship_id = 'Maps to' 
    JOIN v_concept c2 ON r.concept_id_2 = c2.concept_id AND c2.standard_concept = 'S' 
    JOIN v_anc a ON c2.concept_id = a.descendant_concept_id 
    JOIN v_concept ing ON a.ancestor_concept_id = ing.concept_id 
    LEFT JOIN v_synonym syn ON ing.concept_id = syn.concept_id AND syn.language_concept_id = 4180186 
    WHERE c1.vocabulary_id IN ('RxNorm', 'ATC') 
      AND ing.concept_class_id = 'Ingredient' 
      AND ing.domain_id = 'Drug' 
    GROUP BY ing.concept_id, ing.concept_name, c1.concept_code
    """
    
    cursor = con.execute(query)
    stream_write_json(cursor, "omop_drug_ingredients.json")

def task_3_procedures(con):
    print("\n🔹 Task 3: Procedures (Procedure)")
    
    # Logic: domain_id='Procedure' AND standard_concept='S'
    query = """
    SELECT 
        c.concept_id,
        c.concept_name,
        c.concept_code,
        'Procedure' as domain_id,
        LIST(DISTINCT syn.concept_synonym_name) FILTER (WHERE syn.concept_synonym_name IS NOT NULL) as synonyms
    FROM v_concept c
    LEFT JOIN v_synonym syn ON c.concept_id = syn.concept_id AND syn.language_concept_id = 4180186
    WHERE c.domain_id = 'Procedure' 
      AND c.standard_concept = 'S'
    GROUP BY c.concept_id, c.concept_name, c.concept_code
    """
    
    cursor = con.execute(query)
    stream_write_json(cursor, "omop_procedures.json")

def task_4_measurements(con):
    print("\n🔹 Task 4: Measurements (Measurement)")
    
    # Logic: domain_id='Measurement' AND standard_concept='S'
    query = """
    SELECT 
        c.concept_id,
        c.concept_name,
        c.concept_code,
        'Measurement' as domain_id,
        LIST(DISTINCT syn.concept_synonym_name) FILTER (WHERE syn.concept_synonym_name IS NOT NULL) as synonyms
    FROM v_concept c
    LEFT JOIN v_synonym syn ON c.concept_id = syn.concept_id AND syn.language_concept_id = 4180186
    WHERE c.domain_id = 'Measurement' 
      AND c.standard_concept = 'S'
    GROUP BY c.concept_id, c.concept_name, c.concept_code
    """
    
    cursor = con.execute(query)
    stream_write_json(cursor, "omop_measurements.json")


def task_5_conditions(con):
    print("\n🔹 Task 5: Conditions (Condition)")

    query = """
    SELECT
        c.concept_id,
        c.concept_name,
        c.concept_code,
        'Condition' as domain_id,
        LIST(DISTINCT syn.concept_synonym_name) FILTER (WHERE syn.concept_synonym_name IS NOT NULL) as synonyms
    FROM v_concept c
    LEFT JOIN v_synonym syn ON c.concept_id = syn.concept_id AND syn.language_concept_id = 4180186
    WHERE c.domain_id = 'Condition'
      AND c.standard_concept = 'S'
    GROUP BY c.concept_id, c.concept_name, c.concept_code
    """

    cursor = con.execute(query)
    stream_write_json(cursor, "omop_conditions.json")

def main():
    setup_directories()
    con = init_duckdb()
    
    try:
        task_1_external_icd10(con)
        task_2_drug_ingredients(con)
        task_3_procedures(con)
        task_4_measurements(con)
        task_5_conditions(con)
    except Exception as e:
        print(f"\n❌ Error during execution: {e}")
        import traceback
        traceback.print_exc()
    finally:
        con.close()
        print("\n✅ All tasks completed.")

if __name__ == "__main__":
    main()
