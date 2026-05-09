import pandas as pd
import json

CSV_PATH = "alignment_results_no_translation.csv"
OUTPUT_CSV_PATH = "alignment_results_no_translation1.0.csv"
JSON_PATH = "dictionaries/external_drug_cn.json"

def main():
    print(f"Loading {JSON_PATH}...")
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        drug_data = json.load(f)
        
    # Build a lookup dictionary: cn_drug_name -> concept_name_en
    drug_map = {}
    for item in drug_data:
        cn_name = str(item.get("cn_drug_name", "")).strip()
        en_name = str(item.get("concept_name_en", "")).strip()
        if cn_name and en_name:
            drug_map[cn_name] = en_name
            
    print(f"Loaded {len(drug_map)} drug mappings.")
    
    print(f"Loading {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)
    
    # Track changes
    updated_count = 0
    
    def update_drug_name(row):
        nonlocal updated_count
        # Check if it's a drug and matched via LEVEL_0.5_NATIVE
        # Actually, let's just check if domain is drug and source_cn is in our map
        if str(row.get('domain')).lower() == 'drug' and str(row.get('match_method')) == 'LEVEL_0.5_NATIVE':
            source_cn = str(row.get('source_cn')).strip()
            if source_cn in drug_map:
                new_name = drug_map[source_cn]
                if str(row['matched_name_e']) != new_name:
                    row['matched_name_e'] = new_name
                    updated_count += 1
        return row

    print("Applying updates...")
    df = df.apply(update_drug_name, axis=1)
    
    print(f"Updated {updated_count} rows.")
    
    print(f"Saving back to {OUTPUT_CSV_PATH}...")
    df.to_csv(OUTPUT_CSV_PATH, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
