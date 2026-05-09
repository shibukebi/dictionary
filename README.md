# MDD Dictionary Pipeline

This repository contains the current code-only pipeline for building the unified MDD concept dictionary without uploading local raw data, generated dictionaries, model files, or generated outputs.

## Kept in Git

- Core dictionary build scripts
- Qwen translation helper scripts
- Environment files
- Architecture / workflow docs
- Placeholder README files for local data directories

## Kept local only

- Raw input spreadsheets / CSVs
- OMOP source dumps
- Local model weights and indices
- Generated dictionaries
- Generated unified dictionary outputs

## Main scripts

- `build_external_drug_json.py` — builds `external_drug_cn.json` from the annotated ATC workbook and OMOP mappings
- `build_local_dictionaries.py` — builds OMOP-derived JSON dictionaries
- `build_unified_concept_dictionary.py` — builds the unified concept dictionary and reports
- `translate_drug_non_english_with_qwen.py` — translates non-English drug concepts with local Qwen/Ollama
- `merge_translate_procedure_units_with_llm.py` — procedure translation helper

## Expected local structure

Before running the pipeline, place required local files under:

- `INPUT/`
- `dictionaries/`
- `procedure_result/`
- `OMOP_data/` or local OMOP parquet/csv sources expected by the scripts

See the README files inside those folders for details.

## Notes

This repo is intentionally configured so generated data files are not uploaded to GitHub.
