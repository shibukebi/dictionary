#!/usr/bin/env python3
"""Merge procedure units and translate with local LLM (Ollama)."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests


DEFAULT_DEDUP_XLSX = "procedure_result/alignment_results_procedure_qwqmed3_units_dedup_review.xlsx"
DEFAULT_UNITS_CSV = "procedure_result/alignment_results_procedure_qwqmed3_units.csv"
DEFAULT_OUTPUT_XLSX = "procedure_result/procedure_units_merged_llm_translation.xlsx"
DEFAULT_CACHE_JSON = "procedure_result/procedure_unit_translation_cache.json"
DEFAULT_OLLAMA_API = os.environ.get("OLLAMA_API", "http://localhost:11434/api/generate")
DEFAULT_LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5-coder:7b")


def normalize_unit(text: object) -> str:
    if pd.isna(text):
        return ""
    value = unicodedata.normalize("NFKC", str(text))
    value = value.replace("\u3000", " ")
    value = re.sub(r"\s+", " ", value).strip()
    return value


def unit_key(text: object) -> str:
    return normalize_unit(text).lower()


def normalize_status(text: object) -> str:
    value = normalize_unit(text).upper().replace(" ", "")
    return value


def load_json_cache(path: Path) -> Dict[str, Dict[str, object]]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def save_json_cache(path: Path, cache: Dict[str, Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def clip_confidence(value: object) -> float:
    try:
        score = float(value)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, score))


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


def standardize_medical_translation(text: str) -> str:
    s = normalize_unit(text).strip("\"' ")
    if not s:
        return ""

    replacements: List[Tuple[str, str]] = [
        (r"\bembolisation\b", "embolization"),
        (r"\bchemo[- ]?embolisation\b", "chemoembolization"),
        (r"\bchemo[- ]?embolization\b", "chemoembolization"),
        (r"\bcatheterisation\b", "catheterization"),
        (r"\bradio[- ]?frequency\b", "radiofrequency"),
        (r"\bbronchoscopic examination\b", "bronchoscopy"),
        (r"\bendoscopic examination\b", "endoscopy"),
        (r"\btranscatheter arterial chemoembolization\b", "transarterial chemoembolization (TACE)"),
        (r"\btransarterial chemoembolization\b", "transarterial chemoembolization (TACE)"),
        (r"\btace\b", "TACE"),
    ]
    for pattern, replacement in replacements:
        s = re.sub(pattern, replacement, s, flags=re.IGNORECASE)

    s = re.sub(r"\s+", " ", s).strip(" .;")
    return s


def contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def should_manual_review(translation: str, confidence: float, notes: str, threshold: float) -> str:
    warning_words = ("uncertain", "unsure", "ambiguous", "low confidence", "need review", "无法确定", "不确定")
    note_lower = (notes or "").lower()

    if not translation:
        return "Y"
    if contains_cjk(translation):
        return "Y"
    if confidence < threshold:
        return "Y"
    if any(word in note_lower for word in warning_words):
        return "Y"
    return "N"


def build_prompt(term: str) -> str:
    return f"""
You are a clinical terminology translator.
Task: translate the Chinese medical procedure term into professional English terminology.
Rules:
1) Keep medical action and anatomy precise.
2) Use standardized clinical English wording.
3) Do not add explanations outside JSON.
4) If acronym appears (e.g., TACE), preserve acronym in translation.
Return JSON only with keys:
{{
  "medical_translation_en": "...",
  "confidence": 0.0-1.0,
  "notes": "short note"
}}
Chinese term: {term}
""".strip()


def request_llm_translation(
    term: str,
    model: str,
    api_url: str,
    timeout: int,
    retries: int,
    retry_sleep: float,
) -> Tuple[str, float, str]:
    payload = {
        "model": model,
        "prompt": build_prompt(term),
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
    }

    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(api_url, json=payload, timeout=timeout)
            resp.raise_for_status()
            body = resp.json()
            parsed = parse_json_blob(str(body.get("response", "")))
            translation = str(
                parsed.get("medical_translation_en")
                or parsed.get("translation")
                or parsed.get("translated_text")
                or ""
            ).strip()
            confidence = clip_confidence(parsed.get("confidence", 0.0))
            notes = normalize_unit(parsed.get("notes", ""))
            if translation:
                return translation, confidence, notes
            last_err = "empty_translation"
        except Exception as exc:
            last_err = str(exc)
        if attempt < retries:
            time.sleep(retry_sleep * attempt)

    # Fallback keeps non-empty content and forces manual review via low confidence.
    return term, 0.0, f"llm_failed: {last_err[:200]}"


def build_merged_units(dedup_df: pd.DataFrame, units_df: pd.DataFrame) -> List[Dict[str, str]]:
    dedup_map: Dict[str, Dict[str, str]] = {}
    dedup_keys = set()

    for _, row in dedup_df.iterrows():
        raw_unit = normalize_unit(row.get("procedure_unit", ""))
        if not raw_unit:
            continue
        key = unit_key(raw_unit)
        dedup_keys.add(key)
        matched_name = normalize_unit(row.get("final_matched_name_e", ""))
        existing = dedup_map.get(key)
        if existing is None:
            dedup_map[key] = {
                "procedure_unit": raw_unit,
                "final_matched_name_e": matched_name,
            }
        elif not existing["final_matched_name_e"] and matched_name:
            existing["final_matched_name_e"] = matched_name

    no_match = units_df[units_df["final_status"].map(normalize_status) == "NO_MATCH"].copy()
    no_match_map: Dict[str, str] = {}
    no_match_keys = set()
    for _, row in no_match.iterrows():
        raw_unit = normalize_unit(row.get("procedure_unit", ""))
        if not raw_unit:
            continue
        key = unit_key(raw_unit)
        no_match_keys.add(key)
        no_match_map.setdefault(key, raw_unit)

    all_keys = dedup_keys | no_match_keys
    rows: List[Dict[str, str]] = []
    for key in all_keys:
        if key in dedup_keys and key in no_match_keys:
            source_tag = "both"
        elif key in dedup_keys:
            source_tag = "dedup_only"
        else:
            source_tag = "no_match_only"

        if key in dedup_map:
            procedure_unit = dedup_map[key]["procedure_unit"]
            final_name = dedup_map[key]["final_matched_name_e"]
        else:
            procedure_unit = no_match_map[key]
            final_name = ""

        rows.append(
            {
                "unit_key": key,
                "procedure_unit": procedure_unit,
                "final_matched_name_e": final_name,
                "source_tag": source_tag,
            }
        )

    rows.sort(key=lambda x: x["procedure_unit"])
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge procedure units and LLM-translate with Ollama.")
    parser.add_argument("--dedup-xlsx", default=DEFAULT_DEDUP_XLSX)
    parser.add_argument("--units-csv", default=DEFAULT_UNITS_CSV)
    parser.add_argument("--output-xlsx", default=DEFAULT_OUTPUT_XLSX)
    parser.add_argument("--cache-json", default=DEFAULT_CACHE_JSON)
    parser.add_argument("--ollama-api", default=DEFAULT_OLLAMA_API)
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=1.0)
    parser.add_argument("--manual-threshold", type=float, default=0.75)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0, help="For debugging: only process first N rows.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dedup_path = Path(args.dedup_xlsx)
    units_path = Path(args.units_csv)
    output_path = Path(args.output_xlsx)
    cache_path = Path(args.cache_json)

    if not dedup_path.exists():
        raise FileNotFoundError(f"Missing file: {dedup_path}")
    if not units_path.exists():
        raise FileNotFoundError(f"Missing file: {units_path}")

    dedup_df = pd.read_excel(dedup_path)
    units_df = pd.read_csv(units_path)

    required_dedup = {"procedure_unit", "final_matched_name_e"}
    required_units = {"procedure_unit", "final_status"}
    if not required_dedup.issubset(set(dedup_df.columns)):
        raise ValueError(f"dedup xlsx must include columns: {sorted(required_dedup)}")
    if not required_units.issubset(set(units_df.columns)):
        raise ValueError(f"units csv must include columns: {sorted(required_units)}")

    rows = build_merged_units(dedup_df, units_df)
    if args.limit > 0:
        rows = rows[: args.limit]

    cache = load_json_cache(cache_path)
    translated_rows: List[Dict[str, object]] = []

    total = len(rows)
    print(f"[INFO] Merged unique procedure units: {total}")
    for idx, row in enumerate(rows, start=1):
        key = row["unit_key"]
        procedure_unit = row["procedure_unit"]

        cache_hit = cache.get(key, {})
        translation = normalize_unit(cache_hit.get("medical_translation_en", ""))
        confidence = clip_confidence(cache_hit.get("confidence", 0.0))
        notes = normalize_unit(cache_hit.get("notes", ""))

        if not translation:
            translation, confidence, notes = request_llm_translation(
                term=procedure_unit,
                model=args.llm_model,
                api_url=args.ollama_api,
                timeout=args.timeout,
                retries=args.retries,
                retry_sleep=args.retry_sleep,
            )
            translation = standardize_medical_translation(translation)
            cache[key] = {
                "medical_translation_en": translation,
                "confidence": confidence,
                "notes": notes,
                "updated_at": int(time.time()),
            }

        translation = standardize_medical_translation(translation)
        if not translation:
            translation = procedure_unit
            confidence = 0.0
            notes = (notes + " | " if notes else "") + "empty_after_standardize"

        manual_flag = should_manual_review(translation, confidence, notes, args.manual_threshold)

        translated_rows.append(
            {
                "procedure_unit": procedure_unit,
                "final_matched_name_e": normalize_unit(row["final_matched_name_e"]),
                "medical_translation_en": translation,
                "source_tag": row["source_tag"],
                "needs_manual_review": manual_flag,
                "translation_confidence": round(confidence, 4),
                "translation_method": "llm_medical_translation",
            }
        )

        if idx % args.save_every == 0 or idx == total:
            save_json_cache(cache_path, cache)
            print(f"[INFO] Processed {idx}/{total}")

    out_df = pd.DataFrame(translated_rows)[
        [
            "procedure_unit",
            "final_matched_name_e",
            "medical_translation_en",
            "source_tag",
            "needs_manual_review",
            "translation_confidence",
            "translation_method",
        ]
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        out_df.to_excel(writer, sheet_name="merged_translation", index=False)

    print(f"[INFO] Saved output: {output_path}")
    print(f"[INFO] Rows: {len(out_df)}")
    print(f"[INFO] Manual review rows: {(out_df['needs_manual_review'] == 'Y').sum()}")


if __name__ == "__main__":
    main()
