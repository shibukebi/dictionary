#!/usr/bin/env python3
"""Translate non-English drug concept names with local Qwen/Ollama."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Tuple
from urllib import request, error

import pandas as pd


DEFAULT_INPUT_CSV = "procedure_result/unified_concept_dictionary_drug_non_english_concept_name.csv"
DEFAULT_OUTPUT_CSV = "procedure_result/drug_non_english_concept_name_qwen_translation.csv"
DEFAULT_CACHE_JSON = "procedure_result/drug_non_english_concept_name_qwen_translation_cache.json"
DEFAULT_OLLAMA_API = os.environ.get("OLLAMA_API", "http://localhost:11434/api/generate")
DEFAULT_LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:7b-instruct")


def clean_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def parse_json_blob(raw: str) -> Dict[str, object]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}
    return {}


def clip_confidence(value: object) -> float:
    try:
        score = float(value)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, score))


def contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def is_english_like(text: str) -> bool:
    text = clean_text(text)
    return bool(text) and bool(re.search(r"[A-Za-z]", text)) and not contains_cjk(text)


def load_json_cache(path: Path) -> Dict[str, Dict[str, object]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def save_json_cache(path: Path, cache: Dict[str, Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def build_prompt(row: pd.Series) -> str:
    concept_name = clean_text(row.get("concept_name"))
    cn_name = clean_text(row.get("cn_name"))
    code = clean_text(row.get("code"))
    omop_name = clean_text(row.get("omop_concept_name"))
    return f"""
You are a bilingual clinical pharmacology terminology expert.
Task: translate the Chinese drug concept into a standard English medication concept name.

Rules:
1) Output a concise professional English drug concept name.
2) Preserve formulation, composition, strength markers, and abbreviations when clinically meaningful.
3) If the source is a proprietary or TCM product name without a reliable standard English rendering, provide the best direct transliteration or literal standardized drug name.
4) Do not hallucinate a different drug.
5) Return JSON only.

Return JSON with keys:
{{
  "qwen_translation_en": "...",
  "confidence": 0.0,
  "notes": "...",
  "needs_manual_review": "N"
}}

Chinese concept_name: {concept_name}
Chinese cn_name: {cn_name}
ATC/code: {code}
Existing omop_concept_name: {omop_name}
""".strip()


def request_translation(
    row: pd.Series,
    model: str,
    api_url: str,
    timeout: int,
    retries: int,
    retry_sleep: float,
) -> Tuple[str, float, str, str]:
    payload = {
        "model": model,
        "prompt": build_prompt(row),
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
    }

    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            req = request.Request(
                api_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with request.urlopen(req, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            parsed = parse_json_blob(str(body.get("response", "")))
            translation = clean_text(
                parsed.get("qwen_translation_en")
                or parsed.get("medical_translation_en")
                or parsed.get("translation")
            )
            confidence = clip_confidence(parsed.get("confidence", 0.0))
            notes = clean_text(parsed.get("notes", ""))
            manual = clean_text(parsed.get("needs_manual_review", ""))
            if translation:
                return translation, confidence, notes, (manual or "N").upper()
            last_err = "empty_translation"
        except (error.URLError, error.HTTPError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = str(exc)
        if attempt < retries:
            time.sleep(retry_sleep * attempt)

    return "", 0.0, f"llm_failed: {last_err[:200]}", "Y"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Translate non-English drug concept names with local Qwen.")
    parser.add_argument("--input-csv", default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output-csv", default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--cache-json", default=DEFAULT_CACHE_JSON)
    parser.add_argument("--ollama-api", default=DEFAULT_OLLAMA_API)
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_csv)
    output_path = Path(args.output_csv)
    cache_path = Path(args.cache_json)

    if not input_path.exists():
        raise FileNotFoundError(f"Missing file: {input_path}")

    df = pd.read_csv(input_path, dtype=str).fillna("")
    if args.limit > 0:
        df = df.head(args.limit).copy()

    cache = load_json_cache(cache_path)
    output_rows = []
    total = len(df)
    print(f"[INFO] Rows to translate: {total}")

    for idx, row in df.iterrows():
        concept_id = clean_text(row.get("concept_id"))
        cache_key = concept_id or clean_text(row.get("concept_name"))
        cached = cache.get(cache_key, {})
        translation = clean_text(cached.get("qwen_translation_en"))
        confidence = clip_confidence(cached.get("confidence", 0.0))
        notes = clean_text(cached.get("notes"))
        manual = clean_text(cached.get("needs_manual_review", ""))

        if not translation:
            translation, confidence, notes, manual = request_translation(
                row=row,
                model=args.llm_model,
                api_url=args.ollama_api,
                timeout=args.timeout,
                retries=args.retries,
                retry_sleep=args.retry_sleep,
            )
            if not is_english_like(translation):
                manual = "Y"
            cache[cache_key] = {
                "qwen_translation_en": translation,
                "confidence": confidence,
                "notes": notes,
                "needs_manual_review": manual,
                "updated_at": int(time.time()),
            }

        output_row = row.to_dict()
        output_row["qwen_translation_en"] = translation
        output_row["qwen_confidence"] = round(confidence, 4)
        output_row["qwen_notes"] = notes
        output_row["needs_manual_review"] = (manual or "N").upper()
        output_row["translation_source"] = "qwen_local_ollama"
        output_rows.append(output_row)

        processed = len(output_rows)
        if processed % args.save_every == 0 or processed == total:
            save_json_cache(cache_path, cache)
            pd.DataFrame(output_rows).to_csv(output_path, index=False, encoding="utf-8")
            print(f"[INFO] Processed {processed}/{total}")

    print(f"[INFO] Saved output: {output_path}")
    print(f"[INFO] Manual review rows: {sum(1 for row in output_rows if row['needs_manual_review'] == 'Y')}")


if __name__ == "__main__":
    main()
