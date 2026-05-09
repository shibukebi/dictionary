import os
import json
import pandas as pd
import numpy as np
import re
import torch
import math
import requests
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder, models
from transformers import XLMRobertaTokenizer

# --- Configuration ---
INPUT_CSV = "alignment_results_no_translation1.0.csv"
OUTPUT_CSV = "alignment_results_no_translation1.0.csv"
INPUT_WHO_JSON = "dictionaries/external_icd10.json"

# Models
RETRIEVER_MODEL = "cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
LLM_MODEL = "qwen2.5-coder:7b"
OLLAMA_API = "http://localhost:11434/api/generate"

# --- 1. Load Data ---
def load_who_dictionary():
    print("Loading WHO ICD-10 dictionary...")
    with open(INPUT_WHO_JSON, 'r', encoding='utf-8') as f:
        who_data = json.load(f)
        
    who_codes_list = []
    who_descs_list = []
    
    for item in who_data:
        code = str(item.get('concept_code')).strip().upper()
        desc = str(item.get('concept_name')).strip()
        if code and desc:
            who_codes_list.append(code)
            who_descs_list.append(desc)
            
    return who_codes_list, who_descs_list

# --- 2. Semantic Matcher ---
class SemanticMatcher:
    def __init__(self, who_codes, who_descs):
        print("Initializing Semantic Matcher for OBS...")
        self.who_codes = who_codes
        self.who_descs = who_descs
        
        print("Loading SapBERT with XLM-R Tokenizer...")
        try:
            self.retriever = SentenceTransformer(RETRIEVER_MODEL)
            if not isinstance(self.retriever.tokenizer, XLMRobertaTokenizer):
                 print("Forcing XLMRobertaTokenizer...")
                 self.retriever.tokenizer = XLMRobertaTokenizer.from_pretrained(RETRIEVER_MODEL)
        except Exception as e:
            print(f"Failed to load SapBERT with custom modules: {e}")
            print("Fallback to default loading...")
            self.retriever = SentenceTransformer(RETRIEVER_MODEL)
            
        if torch.backends.mps.is_available():
            self.retriever.to('mps')
            
        print("Building WHO Index...")
        embeddings = self.retriever.encode(who_descs, normalize_embeddings=True, show_progress_bar=True)
        d = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(d)
        self.index.add(embeddings)
        
        print("Loading Reranker...")
        self.reranker = CrossEncoder(RERANKER_MODEL)
        
    def match(self, cn_name, top_k=20):
        if not cn_name or str(cn_name) == 'nan': return None
        
        # Recall
        q_emb = self.retriever.encode([cn_name], normalize_embeddings=True)
        D, I = self.index.search(q_emb, top_k)
        
        candidates = []
        pairs = []
        for idx in I[0]:
            if idx < 0: continue
            code = self.who_codes[idx]
            desc = self.who_descs[idx]
            candidates.append({"code": code, "desc": desc})
            pairs.append([cn_name, desc])
            
        # Rerank
        scores = self.reranker.predict(pairs)
        
        # Find best
        best_idx = scores.argmax()
        best_logit = float(scores[best_idx])
        
        # Sigmoid for normalization
        final_score = 1 / (1 + math.exp(-best_logit))
        
        return {
            "who_code": candidates[best_idx]['code'],
            "who_desc": candidates[best_idx]['desc'],
            "match_type": "OBS_ICD_SEMANTIC",
            "confidence": final_score,
            "candidates": candidates[:5]
        }

# --- 3. LLM Judge ---
def match_llm(cn_name, candidates):
    if not candidates: return None
    
    options_str = ""
    letters = ['A', 'B', 'C', 'D', 'E']
    options_map = {}
    
    for i, cand in enumerate(candidates):
        if i >= 5: break
        letter = letters[i]
        options_str += f"{letter}. Code: {cand['code']}, Desc: {cand['desc']}\n"
        options_map[letter] = cand
        
    prompt = f"""病史/症状名称：【{cn_name}】
请分析该中文病史或症状的临床含义，并从以下 WHO 标准 ICD-10 诊断中选择最准确的对应项。重点关注 Z 码（影响健康状态的因素）和 R 码（症状与体征）。
如果都不匹配，请忽略。

备选项：
{options_str}

请严格以 JSON 格式输出，包含 "choice" (A/B/C/D/E) 和 "reason"。
"""
    try:
        payload = {"model": LLM_MODEL, "prompt": prompt, "format": "json", "stream": False}
        res = requests.post(OLLAMA_API, json=payload, timeout=30)
        if res.status_code == 200:
            data = res.json()
            content = json.loads(data.get("response", "{}"))
            choice = content.get("choice", "").upper().strip()
            if choice in options_map:
                return {
                    "who_code": options_map[choice]['code'],
                    "who_desc": options_map[choice]['desc'],
                    "match_type": "OBS_ICD_LLM",
                    "confidence": 0.95,
                    "reason": content.get("reason", "")
                }
    except Exception as e:
        print(f"LLM Error: {e}")
        
    return None

# --- Main Pipeline ---
def main():
    print(f"Loading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    
    # Ensure llm_reasoning is object type so we can assign strings
    if 'llm_reasoning' in df.columns:
        df['llm_reasoning'] = df['llm_reasoning'].astype(object)
    
    # Initialize Semantic Matcher
    who_codes, who_descs = load_who_dictionary()
    semantic_matcher = SemanticMatcher(who_codes, who_descs)
    
    obs_mask = df['domain'].str.lower() == 'obs'
    total_obs = obs_mask.sum()
    print(f"Found {total_obs} OBS records.")
    
    count = 0
    for idx, row in df[obs_mask].iterrows():
        source_cn = str(row['source_cn']).strip()
        count += 1
        
        # Branch B: GENDER
        if 'GENDER' in source_cn.upper():
            if '男' in source_cn:
                df.at[idx, 'matched_id'] = '8507'
                df.at[idx, 'matched_name_e'] = 'Male'
            elif '女' in source_cn:
                df.at[idx, 'matched_id'] = '8532'
                df.at[idx, 'matched_name_e'] = 'Female'
            else:
                df.at[idx, 'matched_id'] = '8551'
                df.at[idx, 'matched_name_e'] = 'Unknown'
            df.at[idx, 'final_score'] = 1.0
            df.at[idx, 'match_method'] = 'OBS_GENDER_RULE'
            continue
            
        # Branch C: SMOKING_HISTORY
        if 'SMOKING_HISTORY' in source_cn.upper():
            if '是' in source_cn or '吸烟' in source_cn:
                df.at[idx, 'matched_name_e'] = 'Current smoker'
            elif '已戒' in source_cn or '戒烟' in source_cn:
                df.at[idx, 'matched_name_e'] = 'Former smoker'
            elif '否' in source_cn or '无' in source_cn or '不吸烟' in source_cn:
                df.at[idx, 'matched_name_e'] = 'Never smoked'
            else:
                df.at[idx, 'matched_name_e'] = 'Unknown'
            df.at[idx, 'final_score'] = 1.0
            df.at[idx, 'match_method'] = 'OBS_SMOKING_RULE'
            continue
            
        # Branch D: DRINKING_HISTORY
        if 'DRINKING_HISTORY' in source_cn.upper():
            if '是' in source_cn or '饮酒' in source_cn:
                df.at[idx, 'matched_name_e'] = 'Current drinking'
            elif '否' in source_cn or '无' in source_cn or '不饮酒' in source_cn:
                df.at[idx, 'matched_name_e'] = 'Never drink'
            else:
                df.at[idx, 'matched_name_e'] = 'Unknown'
            df.at[idx, 'final_score'] = 1.0
            df.at[idx, 'match_method'] = 'OBS_DRINKING_RULE'
            continue
            
        # Branch A: HAS_PAST_ILLNESS
        if 'HAS_PAST_ILLNESS' in source_cn.upper() or '既往史' in source_cn:
            # Preprocessing: remove prefixes
            prefixes_to_remove = ["HAS_PAST_ILLNESS:是:", "HAS_PAST_ILLNESS:否:", "HAS_PAST_ILLNESS:", "既往史：", "既往史:", "前缀："]
            clean_cn = source_cn
            for prefix in prefixes_to_remove:
                clean_cn = clean_cn.replace(prefix, "")
            clean_cn = clean_cn.strip()
            
            if not clean_cn:
                continue # Skip if empty after cleaning
                
            # Semantic Match
            res = semantic_matcher.match(clean_cn)
            
            if res:
                if res['confidence'] < 0.6:
                    llm_res = match_llm(clean_cn, res['candidates'])
                    if llm_res:
                        res = llm_res
                    else:
                        res['match_type'] = "OBS_ICD_SEMANTIC_LOW_CONF"
                
                # Update DataFrame
                df.at[idx, 'matched_id'] = res['who_code']
                df.at[idx, 'matched_name_e'] = res['who_desc']
                df.at[idx, 'final_score'] = res['confidence']
                df.at[idx, 'match_method'] = res['match_type']
                if 'reason' in res:
                    df.at[idx, 'llm_reasoning'] = res['reason']
                    
            continue
            
        # Other OBS fallback (e.g. Death_Confirmed)
        if source_cn == 'Death_Confirmed':
            df.at[idx, 'matched_name_e'] = 'Death'
            df.at[idx, 'final_score'] = 1.0
            df.at[idx, 'match_method'] = 'OBS_DEATH_RULE'
            continue
            
        if count % 50 == 0:
            print(f"Processed {count}/{total_obs} OBS records.")
            
    print(f"Saving updated results to {OUTPUT_CSV}...")
    df.to_csv(OUTPUT_CSV, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
