#!/usr/bin/env bash
# Candidate depth check (docs/candidate_depth.md): would 100 candidates contain many more answers than 50?
#
#   1. train   (GPU)  development bi-encoder (model A recipe: 12,000 development queries, BM25
#                     negatives outputs/ltr/negatives_dev.json, epoch chosen on the tuning slice;
#                     stopped after epoch 3, the epoch model A selected)
#   2. encode  (GPU)  catalog and training-review embeddings of that model
#   3. measure (CPU)  candidate recall at 50 / 100 / mixed 100 on the tuning slice and validation
#
# Usage: bash run_depth.sh [all|train|encode|measure] [WORKERS]
# Only training queries are used. Finished steps are skipped; training resumes after a disconnect.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-python}"
STAGE="${1:-all}"
WORKERS="${2:-2}"
DEV=outputs/ltr/bert-ltr-dev2
DEV_DENSE=outputs/dense/bert-ltr-dev2
NEG=outputs/ltr/negatives_dev.json
NEG_SHA=997b73fe08cc06748f653070c2afb977fbae4124136dfc7ca49b9f27bcfe8181  # negatives of the original model A

want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }
completed() { [ -f "$1" ] && "$PYTHON_BIN" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('completed') else 1)"; }

for f in catalog.json train_gold.json category_taxonomy.txt; do
  [ -f "project_release/$f" ] || { echo "Missing project_release/$f"; exit 1; }
done
if want train; then
  if [ ! -f "$NEG" ]; then
    echo "== BM25 hard negatives (CPU) =="
    "$PYTHON_BIN" scripts/mine_negatives.py
  fi
  "$PYTHON_BIN" -c "import hashlib,sys; sys.exit(0 if hashlib.sha256(open('$NEG','rb').read()).hexdigest()=='$NEG_SHA' else 1)" \
    || { echo "$NEG differs from the negatives of model A"; exit 1; }
  echo "== 1. Development bi-encoder (GPU, resumable) =="
  completed "$DEV/train_log.json" || "$PYTHON_BIN" scripts/train_dense_ltr.py --negatives "$NEG" --output-dir "$DEV" \
    --stop-after-epoch 3
fi
if want encode; then
  echo "== 2. Catalog and training-review embeddings (GPU) =="
  [ -f "$DEV_DENSE/train_reviews.npy" ] || "$PYTHON_BIN" scripts/encode_dense.py --model "$DEV/checkpoint" \
    --tag bert-ltr-dev2 --parts catalog,train
fi
if want measure; then
  echo "== 3. Candidate recall at 50 / 100 (CPU) =="
  "$PYTHON_BIN" scripts/candidate_depth.py --dev-embeddings "$DEV_DENSE" --workers "$WORKERS"
fi
echo "run_depth.sh '$STAGE' finished."
