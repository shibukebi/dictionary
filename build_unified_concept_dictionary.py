import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any, Tuple

import pandas as pd

ROOT = Path('.')
PROC_CSV = ROOT / 'procedure_result' / 'procedure_cn_en_merged_dedup_by_cn.csv'
ALIGN_CSV = ROOT / 'alignment_results_no_translation1.0.csv'
DICT_DIR = ROOT / 'dictionaries'
OUT_CSV = ROOT / 'procedure_result' / 'unified_concept_dictionary.csv'
OUT_LINKED_CSV = ROOT / 'procedure_result' / 'unified_concept_dictionary_with_omop_link.csv'
OUT_UNMATCHED_CSV = ROOT / 'procedure_result' / 'unified_concept_dictionary_omop_unmatched.csv'
OUT_NON_ENGLISH_CSV = ROOT / 'procedure_result' / 'unified_concept_dictionary_non_english_concept_name.csv'
OUT_DRUG_NON_ENGLISH_CSV = ROOT / 'procedure_result' / 'unified_concept_dictionary_drug_non_english_concept_name.csv'
DRUG_TRANSLATION_OVERRIDE_CSV = ROOT / 'procedure_result' / 'drug_non_english_concept_name_qwen_translation.csv'
OUT_JSON = ROOT / 'procedure_result' / 'unified_concept_dictionary.json'
OUT_LIGHT_JSON = ROOT / 'procedure_result' / 'unified_concept_dictionary_light_index.json'
OUT_LIGHT_BY_DOMAIN_DIR = Path('/Users/ashlee/Desktop/onocology') / 'unified_concept_dictionary_light_index_by_domain'
OUT_REPORT = ROOT / 'procedure_result' / 'unified_concept_dictionary_quality_report.json'

TARGET_COLS = ['concept_id', 'concept_name', 'concept_code', 'cn_name', 'code', 'domain_id']
OMOP_LINK_COLS = [
    'omop_concept_id',
    'omop_concept_name',
    'omop_concept_code',
    'omop_domain_id',
    'omop_synonyms',
    'omop_source_dict',
    'omop_match_status',
    'omop_match_method',
]
LIGHT_INDEX_FIELDS = [
    'concept_id',
    'concept_name',
    'concept_name_cn',
    'domain',
] + OMOP_LINK_COLS
EMPTY_LIKE = {'', 'null', 'none', 'nan', 'na', 'n/a', '.', '..', '...', '-', '--', '_', '__'}
CANONICAL_REFERENCE_FILES = [
    'omop_conditions.json',
    'omop_drug_ingredients.json',
    'omop_measurements.json',
    'omop_procedures.json',
]
CONCEPT_NAME_CANDIDATE_FIELDS = [
    'auto_accept_en',
    'preferred_en',
    'llm_translation_en',
    'matched_name_e',
    'omop_concept_name',
]
FULL_WIDTH_PUNCTUATION_MAP = str.maketrans({
    '（': '(',
    '）': ')',
    '：': ':',
    '，': ',',
    '；': ';',
    '？': '?',
    '！': '!',
    '【': '[',
    '】': ']',
    '、': '/',
})
OBS_VALUE_REPLACEMENTS = {
    ':是:': ': yes: ',
    ':否:': ': no: ',
    ':有:': ': present: ',
    ':无:': ': absent: ',
}
PROCEDURE_NAME_REPLACEMENTS = [
    ('Left枕叶', 'Left occipital lobe '),
    ('Right枕叶', 'Right occipital lobe '),
    ('Left枕部', 'Left occipital region '),
    ('Right枕部', 'Right occipital region '),
    ('Left枕', 'Left occipital '),
    ('Right枕', 'Right occipital '),
    ('左枕叶', 'Left occipital lobe '),
    ('右枕叶', 'Right occipital lobe '),
    ('左枕部', 'Left occipital region '),
    ('右枕部', 'Right occipital region '),
    ('左枕', 'Left occipital '),
    ('右枕', 'Right occipital '),
    ('神经导航荧光素钠辅助下', ' with neuronavigation and fluorescein sodium assistance '),
    ('荧光素钠及电生理辅助下', ' with sodium fluorescein and electrophysiological assistance '),
    ('电生理监测下', ' under electrophysiological monitoring '),
    ('B超引导下', ' ultrasound-guided '),
    ('超声引导下', ' ultrasound-guided '),
    ('显微切除术', ' microsurgical resection '),
    ('显微切除', ' microsurgical resection '),
    ('扩大切除术', ' wide excision '),
    ('淋巴结清扫术', ' lymphadenectomy '),
    ('去骨瓣减压', ' decompressive craniectomy '),
    ('穿刺活检', ' puncture biopsy '),
    ('穿刺术', ' puncture '),
    ('造口术', ' ostomy '),
    ('切除术', ' resection '),
    ('活检', ' biopsy '),
    ('穿刺', ' puncture '),
    ('VI区', ' Level VI '),
    ('枕叶', ' occipital lobe '),
    ('枕部', ' occipital region '),
    ('头皮', ' scalp '),
    ('皮肤', ' skin '),
    ('心包', ' pericardial '),
    ('回肠', ' ileal '),
    ('肿瘤', ' tumor '),
    ('肿物', ' mass '),
    ('占位', ' lesion '),
    ('并卒中', ' with stroke '),
    ('放射性脑坏死', ' radiation necrosis '),
    ('转移瘤', ' metastatic tumor '),
    ('卒中', ' stroke '),
]
NON_ENGLISH_REPORT_COLUMNS = [
    'concept_id',
    'concept_name',
    'cn_name',
    'concept_code',
    'code',
    'domain_id',
    'omop_concept_id',
    'omop_concept_name',
    'omop_match_status',
    'omop_match_method',
    'matched_name_e',
    'preferred_en',
    'llm_translation_en',
    'auto_accept_en',
    'source_cn',
    'procedure_unit_cn',
    'source_file',
]


def clean_text(value: Any) -> str:
    if value is None:
        return ''
    s = str(value).strip()
    if s.lower() in EMPTY_LIKE:
        return ''
    return s


def normalize_name(name: str) -> str:
    return ' '.join(clean_text(name).lower().split())


def normalize_token(value: str) -> str:
    cleaned = clean_text(value).lower()
    token_chars = [char if char.isalnum() else '_' for char in cleaned]
    token = ''.join(token_chars).strip('_')
    return token or 'unknown'


def normalize_whitespace(value: Any) -> str:
    return re.sub(r'\s+', ' ', clean_text(value)).strip()


def contains_cjk(value: Any) -> bool:
    text = clean_text(value)
    return any('\u4e00' <= char <= '\u9fff' for char in text)


def contains_latin(value: Any) -> bool:
    return bool(re.search(r'[A-Za-z]', clean_text(value)))


def is_english_like(value: Any) -> bool:
    text = normalize_whitespace(clean_text(value).translate(FULL_WIDTH_PUNCTUATION_MAP))
    return bool(text) and contains_latin(text) and not contains_cjk(text)


def is_non_english_concept_name(value: Any) -> bool:
    text = clean_text(value)
    return not text or contains_cjk(text) or not contains_latin(text)


def replace_obs_value_tokens(value: Any) -> str:
    text = clean_text(value).translate(FULL_WIDTH_PUNCTUATION_MAP)
    for source, target in OBS_VALUE_REPLACEMENTS.items():
        text = text.replace(source, target)
    return normalize_whitespace(text)


def dedupe_duplicate_parenthetical(value: str) -> str:
    text = normalize_whitespace(value)
    if not text.endswith(')') or '(' not in text:
        return text
    prefix, _, suffix = text.rpartition('(')
    prefix = prefix.strip()
    suffix = suffix[:-1].strip()
    if prefix and prefix == suffix:
        return prefix
    return text


def repair_mixed_language_name(value: Any) -> str:
    text = normalize_whitespace(clean_text(value).translate(FULL_WIDTH_PUNCTUATION_MAP))
    if not text or not contains_cjk(text):
        return text

    for source, target in PROCEDURE_NAME_REPLACEMENTS:
        text = text.replace(source, target)

    text = dedupe_duplicate_parenthetical(text)
    text = re.sub(r'\s+([,;:)\]])', r'\1', text)
    text = re.sub(r'([(\[])\s+', r'\1', text)
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    return normalize_whitespace(text)


def serialize_synonyms(value: Any) -> str:
    if isinstance(value, list):
        parts = [clean_text(item) for item in value]
        return ' | '.join(part for part in parts if part)
    return clean_text(value)


def split_serialized_values(value: Any) -> List[str]:
    text = clean_text(value)
    if not text:
        return []
    return [clean_text(part) for part in text.split(' | ') if clean_text(part)]


def dedupe_preserve_order(values: List[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        text = clean_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def first_existing(df: pd.DataFrame, candidates: List[str]) -> str:
    cols_lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in cols_lower:
            return cols_lower[c.lower()]
    return ''


def load_json_list(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    return []


def choose_better_record(current: Dict[str, str], candidate: Dict[str, str]) -> Dict[str, str]:
    def score(record: Dict[str, str]) -> int:
        return sum(
            int(clean_text(record.get(field)) != '')
            for field in ('concept_id', 'concept_name', 'concept_code', 'cn_name', 'external_code')
        )

    if not current:
        return candidate
    return candidate if score(candidate) > score(current) else current


def collapse_unique_records(
    grouped_records: Dict[str, Dict[str, List[Dict[str, str]]]]
) -> Dict[str, Dict[str, Dict[str, str]]]:
    resolved: Dict[str, Dict[str, Dict[str, str]]] = {}
    for domain_id, domain_rows in grouped_records.items():
        resolved[domain_id] = {}
        for key, records in domain_rows.items():
            unique_records = {
                (
                    record['concept_id'],
                    record['concept_name'],
                    record['concept_code'],
                    record['domain_id'],
                ): record
                for record in records
            }
            values = list(unique_records.values())
            if len(values) == 1:
                resolved[domain_id][key] = values[0]
    return resolved


def build_maps() -> Dict[str, Dict[str, str]]:
    cn_by_id: Dict[str, str] = {}
    cn_by_code: Dict[str, str] = {}
    cn_by_name: Dict[str, str] = {}
    ext_code_by_id: Dict[str, str] = {}
    record_by_id: Dict[str, Dict[str, str]] = {}
    records_by_domain_name: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    records_by_domain_code: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    records_by_domain_cn: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))

    for p in sorted(DICT_DIR.glob('*.json')):
        rows = load_json_list(p)
        for r in rows:
            cid = clean_text(r.get('concept_id'))
            cname = clean_text(r.get('concept_name')) or clean_text(r.get('concept_name_en'))
            ccode = clean_text(r.get('concept_code'))
            dcode = clean_text(r.get('atc_code'))
            cn = clean_text(r.get('cn_name')) or clean_text(r.get('cn_drug_name'))
            domain_id = clean_text(r.get('domain_id')).lower()
            record = {
                'concept_id': cid,
                'concept_name': cname,
                'concept_code': ccode,
                'domain_id': domain_id,
                'cn_name': cn,
                'external_code': dcode,
                'source_dict': p.name,
            }

            if cid:
                record_by_id[cid] = choose_better_record(record_by_id.get(cid, {}), record)

            if cid and cn and cid not in cn_by_id:
                cn_by_id[cid] = cn

            for code_candidate in (ccode, dcode):
                if code_candidate and cn and code_candidate not in cn_by_code:
                    cn_by_code[code_candidate] = cn
                if code_candidate and domain_id:
                    records_by_domain_code[domain_id][code_candidate].append(record)

            nm = normalize_name(cname)
            if nm and cn and nm not in cn_by_name:
                cn_by_name[nm] = cn
            if nm and domain_id:
                records_by_domain_name[domain_id][nm].append(record)

            cn_norm = normalize_name(cn)
            if cn_norm and domain_id:
                records_by_domain_cn[domain_id][cn_norm].append(record)

            if cid and dcode and cid not in ext_code_by_id:
                ext_code_by_id[cid] = dcode

    return {
        'cn_by_id': cn_by_id,
        'cn_by_code': cn_by_code,
        'cn_by_name': cn_by_name,
        'ext_code_by_id': ext_code_by_id,
        'record_by_id': record_by_id,
        'record_by_domain_name': collapse_unique_records(records_by_domain_name),
        'record_by_domain_code': collapse_unique_records(records_by_domain_code),
        'record_by_domain_cn': collapse_unique_records(records_by_domain_cn),
    }


def build_omop_name_index() -> Dict[str, Dict[str, Dict[str, str]]]:
    grouped_records: Dict[str, Dict[str, List[Dict[str, str]]]] = {}

    for path in sorted(DICT_DIR.glob('*.json')):
        rows = load_json_list(path)
        for row in rows:
            concept_name = clean_text(row.get('concept_name')) or clean_text(row.get('concept_name_en'))
            concept_id = clean_text(row.get('concept_id'))
            concept_code = clean_text(row.get('concept_code'))
            domain_id = clean_text(row.get('domain_id')).lower()
            normalized_name = normalize_name(concept_name)

            if not normalized_name or not domain_id:
                continue

            grouped_records.setdefault(domain_id, {}).setdefault(normalized_name, []).append(
                {
                    'omop_concept_id': concept_id,
                    'omop_concept_name': concept_name,
                    'omop_concept_code': concept_code,
                    'omop_domain_id': domain_id,
                    'source_dict': path.name,
                }
            )

    resolved_index: Dict[str, Dict[str, Dict[str, str]]] = {}
    ambiguous_index: Dict[str, Dict[str, Dict[str, str]]] = {}
    for domain_id, domain_rows in grouped_records.items():
        resolved_index[domain_id] = {}
        ambiguous_index[domain_id] = {}
        for normalized_name, records in domain_rows.items():
            unique_records = {
                (
                    record['omop_concept_id'],
                    record['omop_concept_name'],
                    record['omop_concept_code'],
                    record['omop_domain_id'],
                ): record
                for record in records
            }
            values = list(unique_records.values())
            if len(values) == 1:
                resolved_index[domain_id][normalized_name] = values[0]
            else:
                ambiguous_index[domain_id][normalized_name] = {
                    'omop_concept_id': '',
                    'omop_concept_name': '',
                    'omop_concept_code': '',
                    'omop_domain_id': domain_id,
                    'source_dict': '',
                    'candidate_count': str(len(values)),
                }

    return {
        'resolved': resolved_index,
        'ambiguous': ambiguous_index,
    }


def build_omop_enrichment_maps() -> Dict[str, Dict[str, Dict[str, str]]]:
    record_by_id: Dict[str, Dict[str, str]] = {}
    name_grouped: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    synonym_grouped: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))

    for path in sorted(DICT_DIR.glob('omop_*.json')):
        for row in load_json_list(path):
            concept_id = clean_text(row.get('concept_id'))
            concept_name = clean_text(row.get('concept_name'))
            concept_code = clean_text(row.get('concept_code'))
            domain_id = clean_text(row.get('domain_id')).lower()
            synonyms = serialize_synonyms(row.get('synonyms'))
            record = {
                'omop_concept_id': concept_id,
                'omop_concept_name': concept_name,
                'omop_concept_code': concept_code,
                'omop_domain_id': domain_id,
                'omop_synonyms': synonyms,
                'omop_source_dict': path.name,
            }
            if concept_id:
                record_by_id[concept_id] = record
            normalized_name = normalize_name(concept_name)
            if domain_id and normalized_name:
                name_grouped[domain_id][normalized_name].append(record)

            raw_synonyms = row.get('synonyms')
            synonym_items = raw_synonyms if isinstance(raw_synonyms, list) else [raw_synonyms]
            for synonym in synonym_items:
                normalized_synonym = normalize_name(synonym)
                if domain_id and normalized_synonym:
                    synonym_grouped[domain_id][normalized_synonym].append(record)

    def collapse(grouped: Dict[str, Dict[str, List[Dict[str, str]]]]) -> Dict[str, Dict[str, Dict[str, str]]]:
        resolved: Dict[str, Dict[str, Dict[str, str]]] = {}
        ambiguous: Dict[str, Dict[str, Dict[str, str]]] = {}
        for domain_id, domain_rows in grouped.items():
            resolved[domain_id] = {}
            ambiguous[domain_id] = {}
            for key, records in domain_rows.items():
                unique_records = {
                    (
                        record['omop_concept_id'],
                        record['omop_concept_name'],
                        record['omop_concept_code'],
                        record['omop_domain_id'],
                    ): record
                    for record in records
                }
                values = list(unique_records.values())
                if len(values) == 1:
                    resolved[domain_id][key] = values[0]
                else:
                    ambiguous[domain_id][key] = {
                        'omop_domain_id': domain_id,
                        'candidate_count': str(len(values)),
                    }
        return {'resolved': resolved, 'ambiguous': ambiguous}

    return {
        'record_by_id': record_by_id,
        'name': collapse(name_grouped),
        'synonym': collapse(synonym_grouped),
    }


def normalize_target(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for column in df.columns:
        out[column] = df[column].map(clean_text)

    cid_col = first_existing(df, ['concept_id', 'matched_id'])
    cname_col = first_existing(df, ['concept_name', 'matched_name_e', 'preferred_en', 'llm_translation_en', 'source_cn'])
    ccode_col = first_existing(df, ['concept_code'])
    cn_col = first_existing(df, ['cn_name', 'source_cn', 'procedure_unit_cn'])
    code_col = first_existing(df, ['code', 'atc_code'])
    domain_col = first_existing(df, ['domain_id', 'domain'])

    out['concept_id'] = df[cid_col].map(clean_text) if cid_col else ''
    out['concept_name'] = df[cname_col].map(clean_text) if cname_col else ''
    out['concept_code'] = df[ccode_col].map(clean_text) if ccode_col else ''
    out['cn_name'] = df[cn_col].map(clean_text) if cn_col else ''
    out['code'] = df[code_col].map(clean_text) if code_col else ''
    out['domain_id'] = df[domain_col].map(clean_text).str.lower() if domain_col else ''

    out['source_file'] = source_name
    for c in TARGET_COLS:
        out[c] = out[c].map(clean_text)

    return out


def apply_fill(df: pd.DataFrame, maps: Dict[str, Dict[str, str]]) -> pd.DataFrame:
    cn_by_id = maps['cn_by_id']
    cn_by_code = maps['cn_by_code']
    cn_by_name = maps['cn_by_name']
    ext_code_by_id = maps['ext_code_by_id']
    record_by_id = maps['record_by_id']
    record_by_domain_name = maps['record_by_domain_name']
    record_by_domain_code = maps['record_by_domain_code']
    record_by_domain_cn = maps['record_by_domain_cn']

    def lookup_record(domain_id: str, concept_name: str, concept_code: str, code: str, cn_name: str) -> Dict[str, str]:
        if domain_id and concept_code and concept_code in record_by_domain_code.get(domain_id, {}):
            return record_by_domain_code[domain_id][concept_code]
        if domain_id and code and code in record_by_domain_code.get(domain_id, {}):
            return record_by_domain_code[domain_id][code]
        normalized_name = normalize_name(concept_name)
        if domain_id and normalized_name and normalized_name in record_by_domain_name.get(domain_id, {}):
            return record_by_domain_name[domain_id][normalized_name]
        normalized_cn = normalize_name(cn_name)
        if domain_id and normalized_cn and normalized_cn in record_by_domain_cn.get(domain_id, {}):
            return record_by_domain_cn[domain_id][normalized_cn]
        return {}

    def enrich_row(row: pd.Series) -> pd.Series:
        domain_id = clean_text(row['domain_id']).lower()
        concept_id = clean_text(row['concept_id'])
        concept_name = clean_text(row['concept_name'])
        concept_code = clean_text(row['concept_code'])
        cn_name = clean_text(row['cn_name'])
        code = clean_text(row['code'])
        concept_id_fill_method = 'source' if concept_id else ''

        matched_record = {}
        if concept_id and concept_id in record_by_id:
            matched_record = record_by_id[concept_id]
        elif not concept_id:
            matched_record = lookup_record(domain_id, concept_name, concept_code, code, cn_name)
            if matched_record:
                concept_id = clean_text(matched_record.get('concept_id'))
                if concept_code and concept_code == clean_text(matched_record.get('concept_code')):
                    concept_id_fill_method = 'dictionary_concept_code'
                elif code and code == clean_text(matched_record.get('external_code')):
                    concept_id_fill_method = 'dictionary_code'
                elif normalize_name(concept_name) == normalize_name(matched_record.get('concept_name')):
                    concept_id_fill_method = 'dictionary_concept_name'
                else:
                    concept_id_fill_method = 'dictionary_cn_name'

        if not matched_record and concept_id and concept_id in record_by_id:
            matched_record = record_by_id[concept_id]

        if not concept_name and matched_record:
            concept_name = clean_text(matched_record.get('concept_name'))

        if not concept_code and matched_record:
            concept_code = clean_text(matched_record.get('concept_code'))

        if not cn_name:
            if concept_id and concept_id in cn_by_id:
                cn_name = cn_by_id[concept_id]
            elif concept_code and concept_code in cn_by_code:
                cn_name = cn_by_code[concept_code]
            elif code and code in cn_by_code:
                cn_name = cn_by_code[code]
            else:
                normalized_name = normalize_name(concept_name)
                if normalized_name and normalized_name in cn_by_name:
                    cn_name = cn_by_name[normalized_name]

        if not code:
            if domain_id == 'measurement' and concept_code:
                code = concept_code
            elif concept_id and concept_id in ext_code_by_id:
                code = ext_code_by_id[concept_id]
            elif matched_record:
                code = clean_text(matched_record.get('external_code'))

        row['concept_id'] = concept_id
        row['concept_name'] = concept_name
        row['concept_code'] = concept_code
        row['cn_name'] = cn_name
        row['code'] = code
        row['concept_id_fill_method'] = concept_id_fill_method
        return row

    df = df.apply(enrich_row, axis=1)
    return df


def dedup(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work['dedup_key'] = work['concept_id']
    missing_id = work['dedup_key'] == ''
    work.loc[missing_id, 'dedup_key'] = work.loc[missing_id, 'cn_name'].map(normalize_name)
    still_missing = work['dedup_key'] == ''
    work.loc[still_missing, 'dedup_key'] = work.loc[still_missing, 'concept_name'].map(normalize_name)
    work['sort_key'] = work['concept_id']
    missing_sort_key = work['sort_key'] == ''
    work.loc[missing_sort_key, 'sort_key'] = work.loc[missing_sort_key, 'cn_name'].map(normalize_name)
    still_missing_sort_key = work['sort_key'] == ''
    work.loc[still_missing_sort_key, 'sort_key'] = work.loc[still_missing_sort_key, 'concept_name'].map(normalize_name)
    work['non_empty_count'] = (
        (work['concept_name'] != '').astype(int)
        + (work['concept_code'] != '').astype(int)
        + (work['cn_name'] != '').astype(int)
        + (work['code'] != '').astype(int)
    )
    work['proc_priority'] = ((work['domain_id'] == 'procedure') & (work['source_file'] == 'procedure_cn_en_merged_dedup_by_cn.csv')).astype(int)
    work['row_order'] = range(len(work))

    work = work.sort_values(
        by=['domain_id', 'dedup_key', 'non_empty_count', 'proc_priority', 'row_order'],
        ascending=[True, True, False, False, True],
        kind='mergesort',
    )
    work = work.drop_duplicates(subset=['domain_id', 'dedup_key'], keep='first')

    work = work.sort_values(by=['domain_id', 'sort_key'], ascending=[True, True], kind='mergesort')
    return work


def assign_generated_concept_ids(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    domain_counters: Dict[str, int] = defaultdict(int)
    generated_counts: Dict[str, int] = defaultdict(int)

    for row_index, row in work.iterrows():
        if clean_text(row['concept_id']):
            continue
        domain_token = normalize_token(row['domain_id'])
        domain_counters[domain_token] += 1
        generated_counts[domain_token] += 1
        generated_id = f"MDD_LOCAL_{domain_token.upper()}_{domain_counters[domain_token]:06d}"
        work.at[row_index, 'concept_id'] = generated_id
        work.at[row_index, 'concept_id_fill_method'] = 'generated_local'

    work.attrs['generated_concept_id_counts'] = dict(generated_counts)
    work.attrs['generated_concept_id_total'] = int(sum(generated_counts.values()))
    return work


def add_omop_links(
    df: pd.DataFrame,
    omop_index: Dict[str, Dict[str, Dict[str, str]]],
    record_by_id: Dict[str, Dict[str, str]],
    omop_enrichment_maps: Dict[str, Dict[str, Dict[str, str]]],
) -> pd.DataFrame:
    resolved = omop_index['resolved']
    ambiguous = omop_index['ambiguous']
    omop_record_by_id = omop_enrichment_maps['record_by_id']
    omop_name_resolved = omop_enrichment_maps['name']['resolved']
    omop_synonym_resolved = omop_enrichment_maps['synonym']['resolved']

    def enrich_from_omop_json(row: pd.Series, result: Dict[str, str]) -> Dict[str, str]:
        domain_id = clean_text(row['domain_id']).lower()
        candidate_ids = [
            clean_text(result.get('omop_concept_id')),
            clean_text(row.get('concept_id')),
        ]
        for candidate_id in candidate_ids:
            if candidate_id and candidate_id in omop_record_by_id:
                omop_record = omop_record_by_id[candidate_id]
                result['omop_synonyms'] = omop_record['omop_synonyms']
                result['omop_source_dict'] = omop_record['omop_source_dict']
                if not clean_text(result.get('omop_concept_id')):
                    result['omop_concept_id'] = omop_record['omop_concept_id']
                    result['omop_concept_name'] = omop_record['omop_concept_name']
                    result['omop_concept_code'] = omop_record['omop_concept_code']
                    result['omop_domain_id'] = omop_record['omop_domain_id']
                    result['omop_match_status'] = 'matched_by_omop_concept_id'
                    result['omop_match_method'] = 'omop_json_concept_id'
                return result

        name_candidates = [
            clean_text(result.get('omop_concept_name')),
            clean_text(row.get('concept_name')),
        ]
        for candidate_name in name_candidates:
            normalized_name = normalize_name(candidate_name)
            if domain_id and normalized_name and normalized_name in omop_name_resolved.get(domain_id, {}):
                omop_record = omop_name_resolved[domain_id][normalized_name]
                result['omop_synonyms'] = omop_record['omop_synonyms']
                result['omop_source_dict'] = omop_record['omop_source_dict']
                if not clean_text(result.get('omop_concept_id')):
                    result['omop_concept_id'] = omop_record['omop_concept_id']
                    result['omop_concept_name'] = omop_record['omop_concept_name']
                    result['omop_concept_code'] = omop_record['omop_concept_code']
                    result['omop_domain_id'] = omop_record['omop_domain_id']
                    result['omop_match_status'] = 'matched_by_omop_name'
                    result['omop_match_method'] = 'omop_json_concept_name'
                return result
            if domain_id and normalized_name and normalized_name in omop_synonym_resolved.get(domain_id, {}):
                omop_record = omop_synonym_resolved[domain_id][normalized_name]
                result['omop_synonyms'] = omop_record['omop_synonyms']
                result['omop_source_dict'] = omop_record['omop_source_dict']
                if not clean_text(result.get('omop_concept_id')):
                    result['omop_concept_id'] = omop_record['omop_concept_id']
                    result['omop_concept_name'] = omop_record['omop_concept_name']
                    result['omop_concept_code'] = omop_record['omop_concept_code']
                    result['omop_domain_id'] = omop_record['omop_domain_id']
                    result['omop_match_status'] = 'matched_by_omop_synonym'
                    result['omop_match_method'] = 'omop_json_synonym'
                return result

        result['omop_synonyms'] = ''
        result['omop_source_dict'] = ''
        return result

    def link_row(row: pd.Series) -> pd.Series:
        domain_id = clean_text(row['domain_id']).lower()
        concept_id = clean_text(row['concept_id'])
        normalized_name = normalize_name(row['concept_name'])

        if concept_id and concept_id in record_by_id:
            match = record_by_id[concept_id]
            result = {
                'omop_concept_id': match['concept_id'],
                'omop_concept_name': match['concept_name'],
                'omop_concept_code': match['concept_code'],
                'omop_domain_id': match['domain_id'],
                'omop_synonyms': '',
                'omop_source_dict': '',
                'omop_match_status': 'matched_by_concept_id',
                'omop_match_method': 'concept_id_dictionary',
            }
            return pd.Series(enrich_from_omop_json(row, result))

        if normalized_name and domain_id in resolved and normalized_name in resolved[domain_id]:
            match = resolved[domain_id][normalized_name]
            result = {
                'omop_concept_id': match['omop_concept_id'],
                'omop_concept_name': match['omop_concept_name'],
                'omop_concept_code': match['omop_concept_code'],
                'omop_domain_id': match['omop_domain_id'],
                'omop_synonyms': '',
                'omop_source_dict': '',
                'omop_match_status': 'matched_by_name',
                'omop_match_method': 'concept_name_exact_norm',
            }
            return pd.Series(enrich_from_omop_json(row, result))

        if normalized_name and domain_id in ambiguous and normalized_name in ambiguous[domain_id]:
            result = {
                'omop_concept_id': '',
                'omop_concept_name': '',
                'omop_concept_code': '',
                'omop_domain_id': domain_id,
                'omop_synonyms': '',
                'omop_source_dict': '',
                'omop_match_status': 'ambiguous_name',
                'omop_match_method': 'concept_name_exact_norm',
            }
            return pd.Series(enrich_from_omop_json(row, result))

        result = {
            'omop_concept_id': '',
            'omop_concept_name': '',
            'omop_concept_code': '',
            'omop_domain_id': '',
            'omop_synonyms': '',
            'omop_source_dict': '',
            'omop_match_status': 'unmatched',
            'omop_match_method': 'concept_name_exact_norm',
        }
        return pd.Series(enrich_from_omop_json(row, result))

    linked = df.copy()
    linked[OMOP_LINK_COLS] = linked.apply(link_row, axis=1)
    for col in OMOP_LINK_COLS:
        linked[col] = linked[col].map(clean_text)
    return linked


def coverage(series: pd.Series) -> float:
    if len(series) == 0:
        return 0.0
    return round(float((series.map(clean_text) != '').mean()), 6)


def clean_linked_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    work = df.copy()
    for column in work.columns:
        work[column] = work[column].map(clean_text)

    before_mask = work['concept_name'].map(is_non_english_concept_name)
    before_by_domain = {
        domain_id: int(mask.sum())
        for domain_id, mask in before_mask.groupby(work['domain_id'])
    }
    cleaned_by_method: Dict[str, int] = defaultdict(int)

    def choose_english_candidate(row: pd.Series) -> Tuple[str, str]:
        candidates: List[Tuple[str, str]] = [
            ('repaired_concept_name', repair_mixed_language_name(row.get('concept_name'))),
            ('source_cn_pattern', repair_mixed_language_name(replace_obs_value_tokens(row.get('source_cn')))),
            ('cn_name_pattern', repair_mixed_language_name(replace_obs_value_tokens(row.get('cn_name')))),
        ]
        candidates.extend((field, normalize_whitespace(row.get(field))) for field in CONCEPT_NAME_CANDIDATE_FIELDS)

        seen = set()
        for method, candidate in candidates:
            candidate = normalize_whitespace(candidate)
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            if is_english_like(candidate):
                return candidate, method
        return normalize_whitespace(row.get('concept_name')), ''

    def clean_row(row: pd.Series) -> pd.Series:
        row = row.copy()
        row['domain_id'] = clean_text(row.get('domain_id')).lower()
        if 'omop_domain_id' in row.index:
            row['omop_domain_id'] = clean_text(row.get('omop_domain_id')).lower()
        if 'concept_name' in row.index:
            row['concept_name'] = normalize_whitespace(clean_text(row.get('concept_name')).translate(FULL_WIDTH_PUNCTUATION_MAP))
        if 'omop_concept_name' in row.index:
            row['omop_concept_name'] = normalize_whitespace(clean_text(row.get('omop_concept_name')).translate(FULL_WIDTH_PUNCTUATION_MAP))

        if is_non_english_concept_name(row.get('concept_name')):
            candidate, method = choose_english_candidate(row)
            if candidate and candidate != row['concept_name'] and is_english_like(candidate):
                row['concept_name'] = candidate
                cleaned_by_method[method] += 1

        return row

    work = work.apply(clean_row, axis=1)

    after_mask = work['concept_name'].map(is_non_english_concept_name)
    non_english_df = work.loc[
        after_mask,
        [column for column in NON_ENGLISH_REPORT_COLUMNS if column in work.columns],
    ].copy()
    non_english_df = non_english_df.sort_values(
        by=['domain_id', 'concept_id'],
        ascending=[True, True],
        kind='mergesort',
    )

    cleaning_report = {
        'concept_name_non_english_before': int(before_mask.sum()),
        'concept_name_non_english_after': int(after_mask.sum()),
        'concept_name_cleaned': int(before_mask.sum() - after_mask.sum()),
        'concept_name_cleaned_by_method': dict(sorted(cleaned_by_method.items())),
        'concept_name_non_english_by_domain_before': before_by_domain,
        'concept_name_non_english_by_domain_after': {
            domain_id: int(mask.sum())
            for domain_id, mask in after_mask.groupby(work['domain_id'])
        },
        'remaining_non_english_output_file': str(OUT_NON_ENGLISH_CSV),
    }
    return work, cleaning_report, non_english_df


def apply_drug_translation_overrides(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if not DRUG_TRANSLATION_OVERRIDE_CSV.exists():
        return df.copy(), {
            'translation_override_file': str(DRUG_TRANSLATION_OVERRIDE_CSV),
            'translation_override_rows': 0,
            'translation_override_applied': 0,
            'translation_override_skipped': 0,
        }

    override_df = pd.read_csv(DRUG_TRANSLATION_OVERRIDE_CSV, dtype=str).fillna('')
    override_columns = {column.lower(): column for column in override_df.columns}
    concept_id_col = override_columns.get('concept_id')
    translation_col = (
        override_columns.get('qwen_translation_en')
        or override_columns.get('medical_translation_en')
        or override_columns.get('translation_en')
        or override_columns.get('concept_name_en')
    )
    confidence_col = override_columns.get('qwen_confidence') or override_columns.get('confidence')
    notes_col = override_columns.get('qwen_notes') or override_columns.get('notes')
    manual_col = override_columns.get('needs_manual_review')

    if not concept_id_col or not translation_col:
        return df.copy(), {
            'translation_override_file': str(DRUG_TRANSLATION_OVERRIDE_CSV),
            'translation_override_rows': int(len(override_df)),
            'translation_override_applied': 0,
            'translation_override_skipped': int(len(override_df)),
            'translation_override_error': 'missing_required_columns',
        }

    override_map: Dict[str, Dict[str, str]] = {}
    skipped = 0
    for _, row in override_df.iterrows():
        concept_id = clean_text(row.get(concept_id_col))
        translation = normalize_whitespace(row.get(translation_col))
        manual_flag = clean_text(row.get(manual_col)).upper() if manual_col else ''
        if not concept_id or not translation or not is_english_like(translation):
            skipped += 1
            continue
        if manual_flag == 'Y':
            skipped += 1
            continue
        override_map[concept_id] = {
            'translation': translation,
            'confidence': clean_text(row.get(confidence_col)) if confidence_col else '',
            'notes': clean_text(row.get(notes_col)) if notes_col else '',
        }

    work = df.copy()
    applied = 0
    for row_index, row in work.iterrows():
        concept_id = clean_text(row.get('concept_id'))
        domain_id = clean_text(row.get('domain_id')).lower()
        override = override_map.get(concept_id)
        if domain_id != 'drug' or not override:
            continue
        work.at[row_index, 'concept_name'] = override['translation']
        if 'llm_translation_en' in work.columns:
            work.at[row_index, 'llm_translation_en'] = override['translation']
        if 'auto_accept_en' in work.columns and not clean_text(work.at[row_index, 'auto_accept_en']):
            work.at[row_index, 'auto_accept_en'] = override['translation']
        applied += 1

    return work, {
        'translation_override_file': str(DRUG_TRANSLATION_OVERRIDE_CSV),
        'translation_override_rows': int(len(override_df)),
        'translation_override_applied': int(applied),
        'translation_override_skipped': int(skipped),
    }


def build_source_json_index(final_df: pd.DataFrame) -> Dict[tuple, Dict[str, Any]]:
    source_index: Dict[tuple, Dict[str, Any]] = {}

    for _, row in final_df.iterrows():
        row_dict = {column: clean_text(row[column]) for column in final_df.columns}
        canonical_domain = clean_text(row_dict.get('omop_domain_id')).lower() or clean_text(row_dict.get('domain_id')).lower()
        canonical_id = clean_text(row_dict.get('omop_concept_id')) or clean_text(row_dict.get('concept_id'))
        if not canonical_domain or not canonical_id:
            continue

        key = (canonical_domain, canonical_id)
        entry = source_index.setdefault(
            key,
            {
                'primary_row': row_dict,
                'zh_terms': [],
                'en_terms': [],
                'omop_synonyms': [],
                'source_records': [],
                'source_origins': [],
                'source_domains': [],
            },
        )

        if clean_text(row_dict.get('omop_concept_id')):
            entry['primary_row'] = row_dict

        entry['zh_terms'].extend(
            [
                row_dict.get('cn_name', ''),
                row_dict.get('source_cn', ''),
                row_dict.get('procedure_unit_cn', ''),
            ]
        )
        entry['en_terms'].extend(
            [
                row_dict.get('concept_name', ''),
                row_dict.get('preferred_en', ''),
                row_dict.get('llm_translation_en', ''),
                row_dict.get('matched_name_e', ''),
            ]
        )
        entry['omop_synonyms'].extend(split_serialized_values(row_dict.get('omop_synonyms', '')))

        non_empty_row = {key_name: value for key_name, value in row_dict.items() if value}
        if non_empty_row:
            entry['source_records'].append(non_empty_row)

        entry['source_origins'].append('chinese_source')
        entry['source_domains'].append(clean_text(row_dict.get('domain_id')).lower() or clean_text(row_dict.get('domain')).lower())
        if row_dict.get('concept_id_fill_method') == 'generated_local':
            entry['source_origins'].append('generated_local')

    for key, entry in source_index.items():
        entry['zh_terms'] = dedupe_preserve_order(entry['zh_terms'])
        entry['en_terms'] = dedupe_preserve_order(entry['en_terms'])
        entry['omop_synonyms'] = dedupe_preserve_order(entry['omop_synonyms'])
        entry['source_origins'] = dedupe_preserve_order(entry['source_origins'])
        entry['source_domains'] = dedupe_preserve_order(entry['source_domains'])
        deduped_records = []
        seen_records = set()
        for record in entry['source_records']:
            record_key = tuple(sorted(record.items()))
            if record_key in seen_records:
                continue
            seen_records.add(record_key)
            deduped_records.append(record)
        entry['source_records'] = deduped_records

    return source_index


def build_reference_concept_entry(
    row: Dict[str, Any],
    source_dict: str,
    source_index: Dict[tuple, Dict[str, Any]],
    maps: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    concept_id = clean_text(row.get('concept_id'))
    concept_name = clean_text(row.get('concept_name')) or clean_text(row.get('concept_name_en'))
    concept_code = clean_text(row.get('concept_code'))
    domain_id = clean_text(row.get('domain_id')).lower()
    raw_cn_name = clean_text(row.get('cn_name')) or clean_text(row.get('cn_drug_name'))
    source_data = source_index.get((domain_id, concept_id), {})
    primary_row = source_data.get('primary_row', {})

    zh_terms = dedupe_preserve_order(
        [
            primary_row.get('cn_name', ''),
            raw_cn_name,
            maps['cn_by_id'].get(concept_id, ''),
            *source_data.get('zh_terms', []),
        ]
    )
    en_terms = dedupe_preserve_order(
        [
            concept_name,
            *source_data.get('en_terms', []),
        ]
    )
    omop_synonyms = dedupe_preserve_order(
        split_serialized_values(serialize_synonyms(row.get('synonyms'))) + source_data.get('omop_synonyms', [])
    )

    code = (
        clean_text(primary_row.get('code'))
        or clean_text(row.get('atc_code'))
        or maps['ext_code_by_id'].get(concept_id, '')
        or (concept_code if domain_id == 'measurement' else '')
    )

    return {
        'concept_id': concept_id,
        'concept_name': concept_name,
        'concept_code': clean_text(primary_row.get('concept_code')) or concept_code,
        'cn_name': zh_terms[0] if zh_terms else '',
        'code': code,
        'domain_id': domain_id,
        'concept_id_fill_method': clean_text(primary_row.get('concept_id_fill_method')) or 'reference_dictionary',
        'omop_concept_id': concept_id,
        'omop_concept_name': concept_name,
        'omop_concept_code': concept_code,
        'omop_domain_id': domain_id,
        'omop_synonyms': omop_synonyms,
        'omop_source_dict': source_dict,
        'omop_match_status': 'reference_dictionary',
        'omop_match_method': 'reference_dictionary',
        'zh_terms': zh_terms,
        'en_terms': en_terms,
        'source_origins': dedupe_preserve_order(['reference_dictionary'] + source_data.get('source_origins', [])),
        'source_domains': source_data.get('source_domains', []),
        'source_records': source_data.get('source_records', []),
    }


def build_local_concept_entry(source_data: Dict[str, Any]) -> Dict[str, Any]:
    primary_row = source_data['primary_row']
    concept_name = (
        clean_text(primary_row.get('omop_concept_name'))
        or clean_text(primary_row.get('concept_name'))
        or clean_text(primary_row.get('cn_name'))
    )

    return {
        'concept_id': clean_text(primary_row.get('concept_id')),
        'concept_name': concept_name,
        'concept_code': clean_text(primary_row.get('concept_code')),
        'cn_name': clean_text(primary_row.get('cn_name')),
        'code': clean_text(primary_row.get('code')),
        'domain_id': clean_text(primary_row.get('domain_id')).lower(),
        'concept_id_fill_method': clean_text(primary_row.get('concept_id_fill_method')),
        'omop_concept_id': clean_text(primary_row.get('omop_concept_id')),
        'omop_concept_name': clean_text(primary_row.get('omop_concept_name')),
        'omop_concept_code': clean_text(primary_row.get('omop_concept_code')),
        'omop_domain_id': clean_text(primary_row.get('omop_domain_id')).lower(),
        'omop_synonyms': source_data.get('omop_synonyms', []),
        'omop_source_dict': clean_text(primary_row.get('omop_source_dict')),
        'omop_match_status': clean_text(primary_row.get('omop_match_status')),
        'omop_match_method': clean_text(primary_row.get('omop_match_method')),
        'zh_terms': source_data.get('zh_terms', []),
        'en_terms': source_data.get('en_terms', []),
        'source_origins': source_data.get('source_origins', []),
        'source_domains': source_data.get('source_domains', []),
        'source_records': source_data.get('source_records', []),
    }


def build_light_index_entry(concept_entry: Dict[str, Any]) -> Dict[str, Any]:
    return {
        'concept_id': clean_text(concept_entry.get('concept_id')),
        'concept_name': clean_text(concept_entry.get('concept_name')),
        'concept_name_cn': clean_text(concept_entry.get('cn_name')),
        'domain': clean_text(concept_entry.get('domain_id')).lower(),
        'omop_concept_id': clean_text(concept_entry.get('omop_concept_id')),
        'omop_concept_name': clean_text(concept_entry.get('omop_concept_name')),
        'omop_concept_code': clean_text(concept_entry.get('omop_concept_code')),
        'omop_domain_id': clean_text(concept_entry.get('omop_domain_id')).lower(),
        'omop_synonyms': concept_entry.get('omop_synonyms', []),
        'omop_source_dict': clean_text(concept_entry.get('omop_source_dict')),
        'omop_match_status': clean_text(concept_entry.get('omop_match_status')),
        'omop_match_method': clean_text(concept_entry.get('omop_match_method')),
    }


def write_light_index_domain_files(light_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    OUT_LIGHT_BY_DOMAIN_DIR.mkdir(parents=True, exist_ok=True)

    grouped_entries: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for entry in light_entries:
        domain = clean_text(entry.get('domain')).lower() or 'unknown'
        grouped_entries[domain].append(entry)

    domain_counts: Dict[str, int] = {}
    for domain, entries in grouped_entries.items():
        output_path = OUT_LIGHT_BY_DOMAIN_DIR / f'{domain}.json'
        payload = {
            'concepts': entries,
            'metadata': {
                'format': 'light_index_json',
                'domain': domain,
                'output_file': str(output_path),
                'total_concepts': len(entries),
                'fields': LIGHT_INDEX_FIELDS,
            },
        }
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding='utf-8',
        )
        domain_counts[domain] = len(entries)

    return {
        'output_dir': str(OUT_LIGHT_BY_DOMAIN_DIR),
        'domains': sorted(domain_counts.keys()),
        'counts': domain_counts,
    }


def write_unified_concept_json(
    final_df: pd.DataFrame,
    maps: Dict[str, Dict[str, str]],
    source_columns: List[str],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    source_index = build_source_json_index(final_df)
    written_keys = set()
    total_concepts = 0
    reference_concepts = 0
    local_concepts = 0
    light_entries: List[Dict[str, Any]] = []

    with OUT_JSON.open('w', encoding='utf-8') as handle, OUT_LIGHT_JSON.open('w', encoding='utf-8') as light_handle:
        handle.write('{\n  "concepts": [\n')
        light_handle.write('{\n  "concepts": [\n')
        first_record = True
        first_light_record = True

        def write_concept_records(concept_entry: Dict[str, Any]) -> None:
            nonlocal first_record, first_light_record

            if not first_record:
                handle.write(',\n')
            json.dump(concept_entry, handle, ensure_ascii=False)
            first_record = False

            light_entry = build_light_index_entry(concept_entry)
            light_entries.append(light_entry)
            if not first_light_record:
                light_handle.write(',\n')
            json.dump(light_entry, light_handle, ensure_ascii=False)
            first_light_record = False

        for filename in CANONICAL_REFERENCE_FILES:
            path = DICT_DIR / filename
            if not path.exists():
                continue
            for row in load_json_list(path):
                concept_id = clean_text(row.get('concept_id'))
                domain_id = clean_text(row.get('domain_id')).lower()
                if not concept_id or not domain_id:
                    continue
                key = (domain_id, concept_id)
                if key in written_keys:
                    continue
                written_keys.add(key)
                concept_entry = build_reference_concept_entry(row, filename, source_index, maps)
                write_concept_records(concept_entry)
                total_concepts += 1
                reference_concepts += 1

        for key in sorted(source_index.keys()):
            if key in written_keys:
                continue
            concept_entry = build_local_concept_entry(source_index[key])
            write_concept_records(concept_entry)
            total_concepts += 1
            local_concepts += 1

        metadata = {
            'format': 'concept_centric_json',
            'output_file': str(OUT_JSON),
            'total_concepts': total_concepts,
            'reference_concepts': reference_concepts,
            'local_concepts': local_concepts,
            'reference_files': CANONICAL_REFERENCE_FILES,
            'source_columns': source_columns,
            'canonical_fields': TARGET_COLS,
            'omop_fields': OMOP_LINK_COLS,
        }
        light_metadata = {
            'format': 'light_index_json',
            'output_file': str(OUT_LIGHT_JSON),
            'total_concepts': total_concepts,
            'fields': LIGHT_INDEX_FIELDS,
            'reference_files': CANONICAL_REFERENCE_FILES,
        }
        handle.write('\n  ],\n  "metadata": ')
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write('\n}\n')
        light_handle.write('\n  ],\n  "metadata": ')
        json.dump(light_metadata, light_handle, ensure_ascii=False, indent=2)
        light_handle.write('\n}\n')

    light_metadata['by_domain'] = write_light_index_domain_files(light_entries)
    OUT_LIGHT_JSON.write_text(
        json.dumps(
            {
                'concepts': light_entries,
                'metadata': light_metadata,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding='utf-8',
    )

    return metadata, light_metadata


def main():
    proc_raw = pd.read_csv(PROC_CSV, dtype=str)
    align_raw = pd.read_csv(ALIGN_CSV, dtype=str)
    source_columns = list(dict.fromkeys(list(proc_raw.columns) + list(align_raw.columns)))

    proc = normalize_target(proc_raw, 'procedure_cn_en_merged_dedup_by_cn.csv')
    proc['domain_id'] = 'procedure'

    align = normalize_target(align_raw, 'alignment_results_no_translation1.0.csv')
    align = align[align['domain_id'] != 'procedure']

    combined = pd.concat([proc, align], ignore_index=True)
    before_rows = len(combined)

    combined = combined[combined['domain_id'].map(clean_text) != '']
    maps = build_maps()
    combined = apply_fill(combined, maps)

    deduped = dedup(combined)
    after_rows = len(deduped)
    deduped = assign_generated_concept_ids(deduped)
    generated_concept_id_total = deduped.attrs.get('generated_concept_id_total', 0)
    generated_concept_id_counts = deduped.attrs.get('generated_concept_id_counts', {})

    output_columns = TARGET_COLS + ['concept_id_fill_method'] + source_columns + ['source_file']
    omop_index = build_omop_name_index()
    omop_enrichment_maps = build_omop_enrichment_maps()
    base_df = deduped[output_columns].copy()
    linked_df = add_omop_links(base_df, omop_index, maps['record_by_id'], omop_enrichment_maps)
    final_df, cleaning_report, remaining_non_english_df = clean_linked_dataframe(linked_df)
    final_df, drug_translation_report = apply_drug_translation_overrides(final_df)
    final_df, cleaning_report_after_override, remaining_non_english_df = clean_linked_dataframe(final_df)
    cleaning_report['post_translation_override'] = cleaning_report_after_override
    final_df.to_csv(OUT_CSV, index=False, encoding='utf-8')
    final_df.to_csv(OUT_LINKED_CSV, index=False, encoding='utf-8')
    unmatched_df = final_df[
        ~final_df['omop_match_status'].isin([
            'matched_by_name',
            'matched_by_concept_id',
            'matched_by_omop_concept_id',
            'matched_by_omop_name',
            'matched_by_omop_synonym',
        ])
    ].copy()
    unmatched_df.to_csv(OUT_UNMATCHED_CSV, index=False, encoding='utf-8')
    remaining_non_english_df.to_csv(OUT_NON_ENGLISH_CSV, index=False, encoding='utf-8')
    drug_non_english_df = remaining_non_english_df[
        remaining_non_english_df['domain_id'].map(clean_text).str.lower() == 'drug'
    ].copy()
    drug_non_english_df.to_csv(OUT_DRUG_NON_ENGLISH_CSV, index=False, encoding='utf-8')
    json_metadata, light_json_metadata = write_unified_concept_json(final_df, maps, source_columns)

    by_domain = {}
    for d, sub in final_df.groupby('domain_id', dropna=False):
        by_domain[d] = {
            'rows': int(len(sub)),
            'cn_name_coverage': coverage(sub['cn_name']),
            'code_coverage': coverage(sub['code']),
        }

    omop_by_domain = {}
    for domain_id, sub in final_df.groupby('domain_id', dropna=False):
        omop_by_domain[domain_id] = {
            'rows': int(len(sub)),
            'matched_by_concept_id': int((sub['omop_match_status'] == 'matched_by_concept_id').sum()),
            'matched_by_omop_concept_id': int((sub['omop_match_status'] == 'matched_by_omop_concept_id').sum()),
            'matched_by_name': int((sub['omop_match_status'] == 'matched_by_name').sum()),
            'matched_by_omop_name': int((sub['omop_match_status'] == 'matched_by_omop_name').sum()),
            'matched_by_omop_synonym': int((sub['omop_match_status'] == 'matched_by_omop_synonym').sum()),
            'ambiguous_name': int((sub['omop_match_status'] == 'ambiguous_name').sum()),
            'unmatched': int((sub['omop_match_status'] == 'unmatched').sum()),
            'match_rate': coverage(sub['omop_concept_id']),
        }

    report = {
        'output_file': str(OUT_CSV),
        'json_output_file': str(OUT_JSON),
        'light_json_output_file': str(OUT_LIGHT_JSON),
        'omop_link_output_file': str(OUT_LINKED_CSV),
        'omop_unmatched_output_file': str(OUT_UNMATCHED_CSV),
        'non_english_concept_name_output_file': str(OUT_NON_ENGLISH_CSV),
        'drug_non_english_concept_name_output_file': str(OUT_DRUG_NON_ENGLISH_CSV),
        'core_columns': TARGET_COLS,
        'source_columns': source_columns,
        'columns': output_columns + OMOP_LINK_COLS,
        'omop_link_columns': output_columns + OMOP_LINK_COLS,
        'total_rows': int(len(final_df)),
        'rows_before_dedup': int(before_rows),
        'rows_after_dedup': int(after_rows),
        'dedup_removed': int(before_rows - after_rows),
        'generated_concept_id_total': int(generated_concept_id_total),
        'generated_concept_id_by_domain': generated_concept_id_counts,
        'json_metadata': json_metadata,
        'light_json_metadata': light_json_metadata,
        'cleaning': cleaning_report,
        'drug_translation_override': drug_translation_report,
        'drug_non_english_concept_name_rows': int(len(drug_non_english_df)),
        'cn_name_coverage': coverage(final_df['cn_name']),
        'code_coverage': coverage(final_df['code']),
        'by_domain': by_domain,
        'omop_matching': {
            'matched_by_concept_id': int((final_df['omop_match_status'] == 'matched_by_concept_id').sum()),
            'matched_by_omop_concept_id': int((final_df['omop_match_status'] == 'matched_by_omop_concept_id').sum()),
            'matched_by_name': int((final_df['omop_match_status'] == 'matched_by_name').sum()),
            'matched_by_omop_name': int((final_df['omop_match_status'] == 'matched_by_omop_name').sum()),
            'matched_by_omop_synonym': int((final_df['omop_match_status'] == 'matched_by_omop_synonym').sum()),
            'ambiguous_name': int((final_df['omop_match_status'] == 'ambiguous_name').sum()),
            'unmatched': int((final_df['omop_match_status'] == 'unmatched').sum()),
            'match_rate': coverage(final_df['omop_concept_id']),
            'by_domain': omop_by_domain,
        },
        'checks': {
            'required_core_columns_present': all(column in final_df.columns for column in TARGET_COLS),
            'source_columns_present': all(column in final_df.columns for column in source_columns),
            'no_empty_concept_id': bool((final_df['concept_id'].map(clean_text) != '').all()),
            'no_empty_domain_id': bool((final_df['domain_id'].map(clean_text) != '').all()),
            'no_empty_concept_name': bool((final_df['concept_name'].map(clean_text) != '').all()),
            'no_full_duplicate_rows': bool(not final_df.duplicated().any()),
            'procedure_only_from_procedure_file': bool((deduped[deduped['domain_id'] == 'procedure']['source_file'] == 'procedure_cn_en_merged_dedup_by_cn.csv').all()),
            'non_procedure_not_from_procedure_file': bool((deduped[deduped['domain_id'] != 'procedure']['source_file'] != 'procedure_cn_en_merged_dedup_by_cn.csv').all()),
            'linked_file_readable': True,
            'unmatched_file_readable': True,
            'non_english_report_readable': True,
            'pandas_readable': True,
        },
    }

    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    _ = pd.read_csv(OUT_CSV, dtype=str)
    _ = pd.read_csv(OUT_LINKED_CSV, dtype=str)
    _ = pd.read_csv(OUT_UNMATCHED_CSV, dtype=str)
    _ = pd.read_csv(OUT_NON_ENGLISH_CSV, dtype=str)
    _ = pd.read_csv(OUT_DRUG_NON_ENGLISH_CSV, dtype=str)

    print(f'Wrote: {OUT_CSV}')
    print(f'Wrote: {OUT_JSON}')
    print(f'Wrote: {OUT_LIGHT_JSON}')
    print(f'Wrote: {OUT_LINKED_CSV}')
    print(f'Wrote: {OUT_UNMATCHED_CSV}')
    print(f'Wrote: {OUT_NON_ENGLISH_CSV}')
    print(f'Wrote: {OUT_DRUG_NON_ENGLISH_CSV}')
    print(f'Wrote: {OUT_REPORT}')
    print(json.dumps({
        'total_rows': report['total_rows'],
        'json_total_concepts': json_metadata['total_concepts'],
        'light_json_total_concepts': light_json_metadata['total_concepts'],
        'cn_name_coverage': report['cn_name_coverage'],
        'code_coverage': report['code_coverage'],
        'dedup_removed': report['dedup_removed'],
        'generated_concept_id_total': report['generated_concept_id_total'],
        'concept_name_non_english_before': cleaning_report['concept_name_non_english_before'],
        'concept_name_non_english_after': cleaning_report_after_override['concept_name_non_english_after'],
        'concept_name_cleaned': cleaning_report_after_override['concept_name_cleaned'],
        'drug_translation_override_applied': drug_translation_report['translation_override_applied'],
        'omop_match_rate': report['omop_matching']['match_rate'],
        'omop_matched_by_concept_id': report['omop_matching']['matched_by_concept_id'],
        'omop_matched_by_omop_concept_id': report['omop_matching']['matched_by_omop_concept_id'],
        'omop_matched_by_name': report['omop_matching']['matched_by_name'],
        'omop_matched_by_omop_name': report['omop_matching']['matched_by_omop_name'],
        'omop_matched_by_omop_synonym': report['omop_matching']['matched_by_omop_synonym'],
        'omop_ambiguous_name': report['omop_matching']['ambiguous_name'],
        'omop_unmatched': report['omop_matching']['unmatched'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
