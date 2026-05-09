#!/usr/bin/env python3
"""
batch_hybrid_query.py - Multi-Code Splitting Version

M4-optimized hybrid query runner with multi-code splitting support:
- Single-time initialization of model/index/DB
- OMP / Torch threading protections for M4
- Multi-code splitting: comma-separated codes (e.g., "C24.006,C34.303,M814000/3")
- Independent matching for each sub-code (P0 + P1)
- Flattened output: 1 source row → N result rows (one per sub-code)
- Morphology code preservation: "M814000/3" treated as atomic
- Memory management: gc.collect() every 500 sub-codes
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import gc
import json
import sqlite3
import sys
import ast
from typing import List, Dict, Tuple

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


torch.set_num_threads(1)


def parse_clinical_string(raw_text: str):
    s = (raw_text or "").strip()
    if not s:
        return {"primary_code": "", "cn_desc": "", "kind": ""}
    parts = s.split(":")
    tag = parts[0].upper() if parts else ""
    if tag == "ICD10" and len(parts) >= 2:
        code_seg = parts[1]
        desc = parts[-1] if ":" in s else (parts[2] if len(parts) > 2 else "")
        main = code_seg.split("+")[0].replace("*", "").strip().upper()
        return {"primary_code": main, "cn_desc": desc.strip(), "kind": "ICD10"}
    if tag == "OBS" and len(parts) >= 4:
        yn = parts[2]
        desc = parts[3]
        if yn.strip() == "是":
            return {"primary_code": "", "cn_desc": desc.strip(), "kind": "OBS"}
        return {"primary_code": "", "cn_desc": "", "kind": "OBS"}
    if tag == "DRUG" and len(parts) >= 2:
        return {"primary_code": "", "cn_desc": parts[1].strip(), "kind": "DRUG"}
    return {"primary_code": "", "cn_desc": s, "kind": ""}

def is_probable_code(s: str) -> bool:
    """Heuristic: code-like if contains digit and (dot or short alphanumeric)"""
    if not s or not isinstance(s, str):
        return False
    has_digit = any(ch.isdigit() for ch in s)
    has_dot = '.' in s
    short = len(s) <= 16
    alnum = any(ch.isalpha() for ch in s)
    return has_digit and (has_dot or (alnum and short))


def parse_text_cell(text):
    """Attempt to parse a text cell as JSON or Python literal.

    Returns parsed object (often dict) if successful, otherwise the
    original string.
    """
    if not text or not isinstance(text, str):
        return text
    # Try json.loads first
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try ast.literal_eval as a safe fallback
    try:
        return ast.literal_eval(text)
    except Exception:
        return text


def split_multi_codes(source_text: str) -> List[Tuple[str, str]]:
    """
    Split comma-separated codes while preserving atomic morphology codes.
    
    Example:
        "C24.006,C34.303,M814000/3" → [("C24.006", original), ("C34.303", original), ("M814000/3", original)]
    
    Returns:
        List of (sub_code, original_row_text) tuples
    """
    original = source_text.strip()
    if not original:
        return []
    
    # Split by comma
    parts = original.split(',')
    results = []
    
    for part in parts:
        sub_code = part.strip()
        if sub_code:  # Skip empty strings
            results.append((sub_code, original))
    
    return results


class M4ForgeMatcher:
    """Hybrid matcher with P0 (code map) and P1 (semantic search)"""
    
    def __init__(self, index_path: str, db_path: str, 
                 model_name: str = 'sentence-transformers/all-MiniLM-L6-v2',
                 top_k: int = 5, alpha: float = 0.7):
        self.index_path = index_path
        self.db_path = db_path
        self.model_name = model_name
        self.top_k = top_k
        self.alpha = alpha
        self.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        
        print('[INFO] 初始化 HybridSearcher...', file=sys.stderr)
        print(f'  Index: {index_path}', file=sys.stderr)
        print(f'  DB: {db_path}', file=sys.stderr)
        print(f'  Model: {model_name}', file=sys.stderr)
        
        # Load model once
        print('[INFO] 加载 SentenceTransformer 模型...', file=sys.stderr)
        self.model = SentenceTransformer(self.model_name, device=self.device)
        
        # Load FAISS index once
        print('[INFO] 加载 FAISS 索引...', file=sys.stderr)
        self.index = faiss.read_index(self.index_path)
        
        # Open DB connection
        print('[INFO] 打开 SQLite 连接...', file=sys.stderr)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        
        # Build in-memory code map for P0 fast path
        self.code_map = {}
        try:
            cur = self.conn.cursor()
            cur.execute("SELECT id, text FROM targets")
            while True:
                rows = cur.fetchmany(100000)
                if not rows:
                    break
                for rid, text in rows:
                    if not text:
                        continue
                    parsed = parse_text_cell(text)
                    if isinstance(parsed, dict):
                        code = parsed.get('concept_code') or parsed.get('code') or parsed.get('concept_id')
                        if code is not None:
                            try:
                                self.code_map[str(code).upper()] = int(rid)
                            except Exception:
                                # fallback: coerce to string key
                                self.code_map[str(code).upper()] = int(rid)
                    else:
                        # text wasn't structured; skip
                        continue
            print(f"[INFO] 代码映射表加载: {len(self.code_map)} 条目", file=sys.stderr)
        except Exception as e:
            print(f'[WARN] 代码映射表构建失败: {e}', file=sys.stderr)
        
        self.query_count = 0
        self.subcode_count = 0
    
    def roll_up_match(self, code: str) -> int:
        c = (code or "").strip().upper()
        if not c or len(c) < 3:
            return -1
        cur = c
        while len(cur) >= 3:
            if cur in self.code_map:
                return int(self.code_map[cur])
            if cur.endswith("."):
                cur = cur[:-1]
                continue
            cur = cur[:-1]
        return -1
    
    def search(self, query_text: str) -> List[Dict]:
        """
        Hybrid search: P0 (code map) → P1 (semantic)
        
        Returns list of dicts: {db_id, semantic, tfidf, score, text, flag}
        """
        try:
            q = query_text.strip().upper()
            if not q:
                return []
            
            # P0: Direct code mapping
            if is_probable_code(q):
                tid = self.roll_up_match(q)
                if tid == -1:
                    pass
                else:
                    cur = self.conn.cursor()
                    cur.execute("SELECT text FROM targets WHERE id = ?", (int(tid),))
                    row = cur.fetchone()
                    name = ''
                    if row:
                        parsed = parse_text_cell(row[0])
                        if isinstance(parsed, dict):
                            name = parsed.get('concept_name') or parsed.get('name') or str(parsed)
                        else:
                            name = row[0]
                    return [{
                        'db_id': tid,
                        'semantic': 1.0,
                        'tfidf': 1.0,
                        'score': 1.0,
                        'text': name,
                        'flag': 'HIGH'
                    }]
            
            # P1: Semantic search with dynamic alpha
            alpha = 0.1 if is_probable_code(q) else self.alpha
            
            q_emb = self.model.encode([q], convert_to_numpy=True, device=self.device)
            faiss.normalize_L2(q_emb)
            
            D, I = self.index.search(q_emb.astype('float32'), self.top_k * 10)
            
            ids = I[0]
            dists = D[0]
            
            cur = self.conn.cursor()
            candidates = []
            real_ids = []
            sem_scores = []
            
            for idx, dist in zip(ids, dists):
                if idx < 0:
                    continue
                db_id = int(idx) + 1
                cur.execute("SELECT id, text FROM targets WHERE id = ?", (db_id,))
                row = cur.fetchone()
                if not row:
                    continue
                real_ids.append(row[0])
                text = row[1]
                parsed = parse_text_cell(text)
                if isinstance(parsed, dict):
                    text = parsed.get('concept_name') or parsed.get('name') or str(parsed)
                
                candidates.append(text)
                sem_scores.append(float(dist))
                if len(candidates) >= self.top_k:
                    break
            
            if len(candidates) == 0:
                return []
            
            # TF-IDF reranking
            try:
                vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 3))
                mat = vectorizer.fit_transform([q] + candidates)
                qv = mat[0]
                cand_mat = mat[1:]
                tfidf_scores = (cand_mat @ qv.T).toarray().ravel()
            except Exception:
                tfidf_scores = np.zeros(len(candidates), dtype=float)
            
            # Normalize scores
            sem_arr = np.array(sem_scores)
            tfidf_arr = np.array(tfidf_scores)
            sem_range = np.ptp(sem_arr) if len(sem_arr) > 0 else 1.0
            tfidf_range = np.ptp(tfidf_arr) if len(tfidf_arr) > 0 else 1.0
            
            if sem_range == 0:
                sem_norm = np.zeros_like(sem_arr)
            else:
                sem_norm = (sem_arr - sem_arr.min()) / (sem_range + 1e-12)
            
            if tfidf_range == 0:
                tfidf_norm = np.zeros_like(tfidf_arr)
            else:
                tfidf_norm = (tfidf_arr - tfidf_arr.min()) / (tfidf_range + 1e-12)
            
            final_scores = alpha * (1.0 / (1.0 + sem_norm)) + (1 - alpha) * tfidf_norm
            
            results = []
            for i, rid in enumerate(real_ids):
                results.append({
                    'db_id': int(rid),
                    'semantic': float(sem_arr[i]),
                    'tfidf': float(tfidf_arr[i]),
                    'score': float(final_scores[i]),
                    'text': candidates[i],
                    'flag': 'HIGH' if final_scores[i] >= 0.6 else 'LOW'
                })
            
            results = sorted(results, key=lambda x: x['score'], reverse=True)[:self.top_k]
            
            # Memory management
            self.query_count += 1
            if self.query_count % 1000 == 0:
                gc.collect()
                if torch.backends.mps.is_available():
                    try:
                        torch.mps.empty_cache()
                    except Exception:
                        pass
            
            return results
        
        except Exception as e:
            print(f"[ERROR] 查询失败: {e}", file=sys.stderr)
            return []
    
    def close(self):
        """Close database connection"""
        try:
            if self.conn:
                self.conn.close()
        except Exception:
            pass


def read_sources(path: str) -> List[Dict]:
    """Read and parse source concept CSV"""
    items = []
    
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        
        if reader.fieldnames is None:
            raise ValueError("CSV 无法解析")
        
        # Try to detect column
        target_col = None
        for col_name in ['text', 'source_concept_id', 'source_text']:
            if col_name in reader.fieldnames:
                target_col = col_name
                break
        
        if target_col is None:
            target_col = reader.fieldnames[0]
        
        print(f"[INFO] 使用列: '{target_col}'", file=sys.stderr)
        
        for row in reader:
            raw = row.get(target_col, '')
            if raw is None:
                continue
            cell = raw.strip()
            if target_col == 'text' and cell:
                parsed = parse_text_cell(cell)
                if isinstance(parsed, dict):
                    code_val = parsed.get('concept_code') or parsed.get('code') or parsed.get('concept_id')
                    if code_val is not None:
                        cell = str(code_val).strip()
                    else:
                        # fallback to a human-readable name if available
                        cell = str(parsed.get('concept_name') or parsed.get('name') or '').strip()
                else:
                    cell = cell
            if cell:
                parsed = parse_clinical_string(cell)
                items.append({
                    "original_row_text": cell,
                    "primary_code": parsed.get("primary_code", ""),
                    "original_cn_desc": parsed.get("cn_desc", "")
                })
    
    print(f"[INFO] 读取 {len(items)} 条源记录", file=sys.stderr)
    return items


def run_batch(index_path: str, db_path: str, sources_path: str, out_path: str,
              model: str, top_k: int, alpha: float):
    """
    Batch query with multi-code splitting:
    
    1. Read each source row
    2. Split by comma → sub-codes（当输入为多码字符串）
    3. For each sub-code, call matcher.search()
    4. Write flattened results (1 source → N result rows)
    5. Preserve original_row_text and original_cn_desc for post-processing
    """
    
    # Initialize matcher (one-time load)
    print(f"[INFO] 初始化匹配器...", file=sys.stderr)
    matcher = M4ForgeMatcher(index_path, db_path, model, top_k, alpha)
    
    # Read sources
    sources = read_sources(sources_path)
    total_sources = len(sources)
    
    print(f"[INFO] 开始批量查询 {total_sources} 条源记录...", file=sys.stderr)
    
    with open(out_path, 'w', newline='', encoding='utf-8') as outf:
        writer = csv.writer(outf)
        
        # Header: added 'original_row_text' for traceability
        writer.writerow([
            'original_row_text',
            'original_cn_desc',
            'sub_code',              # 拆分后的单个代码
            'matched_id',            # 目标ID
            'semantic_score',        # 语义相似度
            'tfidf_score',          # TF-IDF得分
            'final_score',          # 综合得分
            'matched_name',         # 目标名称
            'flag',                  # HIGH / LOW / NO_MATCH
            'warning'               # WARNING: Semantic Inconsistency
        ])
        outf.flush()
        
        subcode_count = 0
        
        for src_idx, source_item in enumerate(sources, 1):
            # Progress logging
            if src_idx % 500 == 0:
                print(f"[INFO] 进度: {src_idx}/{total_sources} 源记录, "
                      f"{subcode_count} 子代码已处理", file=sys.stderr)
                outf.flush()
            
            original_text = source_item["original_row_text"]
            original_cn = source_item["original_cn_desc"]
            primary_code = source_item["primary_code"]
            
            # If the row itself is a multi-code CSV string, split; otherwise use primary_code
            sub_codes = split_multi_codes(original_text) if "," in original_text else (
                [(primary_code, original_text)] if primary_code else [(original_text, original_text)]
            )
            
            if not sub_codes:
                # Empty row
                writer.writerow([original_text, original_cn, '', '', '', '', '', 'NO_MATCH', ''])
                continue
            
            # Process each sub-code independently
            for sub_code, original_text in sub_codes:
                wrote_any = False
                # P0: 优先使用代码回溯匹配
                if is_probable_code(sub_code):
                    tid = matcher.roll_up_match(sub_code)
                    if tid != -1:
                        cur = matcher.conn.cursor()
                        cur.execute("SELECT text FROM targets WHERE id = ?", (int(tid),))
                        row = cur.fetchone()
                        name = ''
                        if row:
                            parsed_text = parse_text_cell(row[0])
                            if isinstance(parsed_text, dict):
                                name = parsed_text.get('concept_name') or parsed_text.get('name') or str(parsed_text)
                            else:
                                name = row[0]
                        warn = ''
                        try:
                            if original_cn:
                                cn_emb = matcher.model.encode([original_cn], convert_to_numpy=True, device=matcher.device)
                                en_emb = matcher.model.encode([str(name)], convert_to_numpy=True, device=matcher.device)
                                faiss.normalize_L2(cn_emb)
                                faiss.normalize_L2(en_emb)
                                sim = float(np.dot(cn_emb[0], en_emb[0]))
                                if sim < 0.45:
                                    warn = 'WARNING: Semantic Inconsistency'
                        except Exception:
                            warn = ''
                        writer.writerow([
                            original_text,
                            original_cn,
                            sub_code,
                            tid,
                            f"{1.0:.6f}",
                            f"{1.0:.6f}",
                            f"{1.0:.6f}",
                            name,
                            'HIGH',
                            warn
                        ])
                        wrote_any = True
                
                # P1: 保底路径，使用中文描述进行语义搜索
                if not wrote_any:
                    qtext = original_cn.strip() or sub_code.strip()
                    results = matcher.search(qtext)
                
                    if not results:
                        writer.writerow([
                            original_text, original_cn, sub_code, '', '', '', '', 'NO_MATCH', ''
                        ])
                    else:
                        for result in results:
                            warn = ''
                            try:
                                if original_cn:
                                    cn_emb = matcher.model.encode([original_cn], convert_to_numpy=True, device=matcher.device)
                                    en_emb = matcher.model.encode([str(result.get('text', ''))], convert_to_numpy=True, device=matcher.device)
                                    faiss.normalize_L2(cn_emb)
                                    faiss.normalize_L2(en_emb)
                                    sim = float(np.dot(cn_emb[0], en_emb[0]))
                                    if sim < 0.45:
                                        warn = 'WARNING: Semantic Inconsistency'
                            except Exception:
                                warn = ''
                            writer.writerow([
                                original_text,
                                original_cn,
                                sub_code,
                                result.get('db_id', ''),
                                f"{result.get('semantic', 0.0):.6f}",
                                f"{result.get('tfidf', 0.0):.6f}",
                                f"{result.get('score', 0.0):.6f}",
                                result.get('text', ''),
                                result.get('flag', 'LOW'),
                                warn
                            ])
                
                subcode_count += 1
                
                # Memory management: gc every 500 sub-codes
                if subcode_count % 500 == 0:
                    gc.collect()
                    if torch.backends.mps.is_available():
                        try:
                            torch.mps.empty_cache()
                        except Exception:
                            pass
            
            outf.flush()
    
    matcher.close()
    
    print(f"[INFO] ✅ 批量查询完成！", file=sys.stderr)
    print(f"[INFO] 源记录数: {total_sources}", file=sys.stderr)
    print(f"[INFO] 子代码总数: {subcode_count}", file=sys.stderr)
    print(f"[INFO] 输出文件: {out_path}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description="M4-优化的医学对齐批量查询（支持多值代码拆分）"
    )
    parser.add_argument('sources_path', help='源概念 CSV 路径')
    parser.add_argument('index_path', help='FAISS 索引路径')
    parser.add_argument('db_path', help='SQLite 数据库路径')
    parser.add_argument('out_path', help='输出 CSV 路径')
    parser.add_argument('--model', default='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
                        help='SentenceTransformer 模型名')
    parser.add_argument('--top-k', type=int, default=5,
                        help='返回的top-k匹配数')
    parser.add_argument('--alpha', type=float, default=0.7,
                        help='语义权重（1-alpha为TF-IDF权重）')
    
    args = parser.parse_args()
    
    run_batch(
        args.index_path,
        args.db_path,
        args.sources_path,
        args.out_path,
        args.model,
        args.top_k,
        args.alpha
    )


if __name__ == '__main__':
    main()
