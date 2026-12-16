#!/usr/bin/env bash
# 100 test candidates instead of 50 (docs/candidate_depth.md).
#
#   1. encode     (GPU)  LTR model B: test-review embeddings (catalog embeddings come from run_ance.sh)
#   2. candidates (CPU)  the 50 submitted candidates + the next 50 of the same first stage
#   3. score      (GPU)  both cross-encoders (model B) on the 50 added candidates only (resumable)
#   4. final      (CPU)  join the scores, fuse with the committed w 0.5 and hub penalty, z-scores scaled on
#                        the 50 submitted candidates (so their fusion is unchanged) -> outputs/deep/final/
#
# Usage: bash run_deep.sh [all|encode|candidates|score|final] [WORKERS]
# Needs outputs/memory/candidates_exp_test.json and outputs/memory/scores/{rerank,hardneg}_exp_test.npy
# (the submitted candidates and their scores) and the model-B checkpoints. No setting is chosen on test data.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-python}"
STAGE="${1:-all}"
WORKERS="${2:-2}"
B_DENSE=outputs/dense/bert-ltr-full
D=outputs/deep
want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }

for f in project_release/catalog.json project_release/train_gold.json project_release/test_queries.json \
         outputs/memory/candidates_exp_test.json; do
  [ -f "$f" ] || { echo "Missing $f"; exit 1; }
done
if want encode; then
  echo "== 1. LTR model B: test-review embeddings (GPU) =="
  [ -f "$B_DENSE/catalog.npy" ] || "$PYTHON_BIN" scripts/encode_dense.py --model outputs/ltr/bert-ltr-full/checkpoint \
    --tag bert-ltr-full --parts catalog
  [ -f "$B_DENSE/test_reviews.npy" ] || "$PYTHON_BIN" scripts/encode_dense.py --model outputs/ltr/bert-ltr-full/checkpoint \
    --tag bert-ltr-full --parts test
fi
if want candidates; then
  echo "== 2. 100 candidates per test query (CPU) =="
  [ -f "$D/candidates_test_extra.json" ] || "$PYTHON_BIN" scripts/extend_candidates.py build \
    --base outputs/memory/candidates_exp_test.json --workers "$WORKERS"
fi
if want score; then
  echo "== 3. Cross-encoder scores for the 50 added candidates (GPU, resumable) =="
  for model in rerank hardneg; do
    [ -f "$D/scores_${model}_extra.npy" ] || "$PYTHON_BIN" scripts/score_cross_encoder.py \
      --checkpoint outputs/$model/ce-full/checkpoint --candidates "$D/candidates_test_extra.json" --output "$D/scores_${model}_extra.npy"
  done
fi
if want final; then
  echo "== 4. Final file: committed w and hub penalty (CPU) =="
  "$PYTHON_BIN" scripts/extend_candidates.py combine --base-scores "outputs/memory/scores/{model}_exp_test.npy"
  "$PYTHON_BIN" scripts/make_final.py --candidates "$D/candidates_test100.json" \
    --rerank-scores "$D/scores_rerank_test100.npy" --hardneg-scores "$D/scores_hardneg_test100.npy" \
    --selection artifacts/experiments/memory_proxy.json --hub-penalty artifacts/hub_penalty.json --zscore-depth 50 --output-dir "$D/final"
  "$PYTHON_BIN" scripts/validate_submission.py "$D/final/2024320020_final.csv"
fi
echo "run_deep.sh '$STAGE' finished."
