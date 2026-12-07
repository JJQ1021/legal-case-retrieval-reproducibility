#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LECARD_DIR:?Set LECARD_DIR to the extracted LeCaRD v1 data directory}"
: "${BGE_M3_PATH:?Set BGE_M3_PATH to a pinned local model snapshot}"
export LEGAL_IR_WORK="${LEGAL_IR_WORK:-$PWD/work}"
export LEGAL_IR_RESULTS="${LEGAL_IR_RESULTS:-$PWD/results}"
export TOKENIZERS_PARALLELISM=false
python src/data_prep.py
python src/build_index.py
python src/exp1_compare.py
for mode in full fact; do
  python scripts/evaluate_saved_runs.py --runs "$LEGAL_IR_WORK/runs_${mode}.json" --qrels "$LEGAL_IR_WORK/qrels.json" --split "$LEGAL_IR_WORK/split.json" --output "$LEGAL_IR_RESULTS/aligned_${mode}"
done
