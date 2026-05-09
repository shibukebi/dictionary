#!/usr/bin/env bash
set -euo pipefail

echo "Creating conda environment 'mdd' from environment.yml..."
if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found. Please install Miniconda or Anaconda and retry." >&2
  exit 1
fi

conda env create -f environment.yml || conda env update -f environment.yml
echo "Activate environment with: conda activate mdd"

echo "If you prefer venv/pip, run:"
echo "  python3 -m venv .venv"
echo "  source .venv/bin/activate"
echo "  pip install -r requirements.txt"

echo "Note: For GPU PyTorch, follow official instructions if conda resolver fails."
