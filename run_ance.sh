#!/usr/bin/env bash
# Second-round bi-encoder (hybrid hard negatives) and the test file built on it (docs/ance_round2.md).
#
#   1. encode-b   (GPU)  LTR model B: catalog + training reviews
#   2. mine       (CPU)  hybrid negatives for the 20,000 training queries: BM25 v2 (no review
#                        expansion) + 3 z(LTR model B), top 50 minus the correct product
#   3. train      (GPU)  new bi-encoder from bert-base-uncased, same recipe as model B
#                        (schedule 4, stop after epoch 3), negatives from step 2
#   4. encode-new (GPU)  new bi-encoder: catalog + test reviews
#   5. candidates (CPU)  test top 50: BM25 v2 + review expansion + 3 z(new bi-encoder)
#   6. score      (GPU)  both cross-encoders (model B) on the new candidates
#   7. final      (CPU)  fusion w 0.5 + hub penalty (committed settings) -> outputs/ance/final/
#
# Usage: bash run_ance.sh [all|encode-b|mine|train|encode-new|candidates|score|final] [WORKERS]
# Every step skips work that is already finished, and training and scoring resume after an
# interruption, so the same command can simply be run again after a Colab disconnect.
# Only training data is used to train; no setting is chosen on test data.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-python}"
STAGE="${1:-all}"
WORKERS="${2:-2}"
MODELS_URL="${MODELS_URL:-https://drive.google.com/file/d/1BM16spl36PTRRuj8Tl8XxWP2iO6fwucc/view?usp=sharing}"
B_DENSE=outputs/dense/bert-ltr-full
NEW=outputs/ltr2/bert-ltr2-full
NEW_DENSE=outputs/dense/bert-ltr2-full
A=outputs/ance
EPOCH=$("$PYTHON_BIN" -c "import json; print(json.load(open('artifacts/experiments/ltr_bert.json'))['training']['bert-ltr-dev']['selected_epoch'])")
mkdir -p "$A"

want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }
completed() { [ -f "$1" ] && "$PYTHON_BIN" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('completed') else 1)"; }

for f in catalog.json train_gold.json test_queries.json category_taxonomy.txt; do
  [ -f "project_release/$f" ] || { echo "Missing project_release/$f"; exit 1; }
done

if want encode-b || want score; then
  if [ ! -f outputs/ltr/bert-ltr-full/checkpoint/model.safetensors ] || [ ! -f outputs/rerank/ce-full/checkpoint/model.safetensors ] \
     || [ ! -f outputs/hardneg/ce-full/checkpoint/model.safetensors ]; then
    echo "== Model-B checkpoints (verified against artifacts/model_manifest.json) =="
    if [ -f models_2024320020.zip ]; then
      "$PYTHON_BIN" scripts/fetch_models.py --zip models_2024320020.zip
    else
      "$PYTHON_BIN" scripts/fetch_models.py --url "$MODELS_URL"
    fi
  fi
fi

if want encode-b; then
  echo "== 1. LTR model B: catalog and training-review embeddings (GPU) =="
  [ -f "$B_DENSE/catalog.npy" ] || "$PYTHON_BIN" scripts/encode_dense.py --model outputs/ltr/bert-ltr-full/checkpoint \
    --tag bert-ltr-full --parts catalog
  [ -f "$B_DENSE/train_reviews.npy" ] || "$PYTHON_BIN" scripts/encode_dense.py --model outputs/ltr/bert-ltr-full/checkpoint \
    --tag bert-ltr-full --parts train
fi

if want mine; then
  echo "== 2. Hybrid hard negatives for the 20,000 training queries (CPU) =="
  [ -f "$A/negatives_full.json" ] || "$PYTHON_BIN" scripts/mine_hybrid_negatives.py --sets full \
    --full-embeddings "$B_DENSE" --alpha-from artifacts/experiments/ltr_bert.json --output-dir "$A" --workers "$WORKERS"
fi

if want train; then
  echo "== 3. Second-round bi-encoder: schedule 4, stop after epoch $EPOCH (GPU, resumable) =="
  completed "$NEW/train_log.json" || "$PYTHON_BIN" scripts/train_dense_ltr.py --negatives "$A/negatives_full.json" \
    --allow-dense-negatives --output-dir "$NEW" --stop-after-epoch "$EPOCH"
fi

if want encode-new; then
  echo "== 4. New bi-encoder: catalog and test-review embeddings (GPU) =="
  [ -f "$NEW_DENSE/catalog.npy" ] || "$PYTHON_BIN" scripts/encode_dense.py --model "$NEW/checkpoint" --tag bert-ltr2-full --parts catalog
  [ -f "$NEW_DENSE/test_reviews.npy" ] || "$PYTHON_BIN" scripts/encode_dense.py --model "$NEW/checkpoint" --tag bert-ltr2-full --parts test
fi

if want candidates; then
  echo "== 5. Test candidates: BM25 v2 + review expansion + 3 z(new bi-encoder), top 50 (CPU) =="
  [ -f "$A/candidates_test.json" ] || "$PYTHON_BIN" scripts/make_candidates.py --splits test \
    --test-embeddings "$NEW_DENSE" --alpha-from artifacts/experiments/ltr_bert.json --output-dir "$A" --workers "$WORKERS"
fi

if want score; then
  echo "== 6. Cross-encoder scores for the new test candidates (GPU, resumable) =="
  for model in rerank hardneg; do
    [ -f "$A/scores_${model}_test.npy" ] || "$PYTHON_BIN" scripts/score_cross_encoder.py \
      --checkpoint outputs/$model/ce-full/checkpoint --candidates "$A/candidates_test.json" --output "$A/scores_${model}_test.npy"
  done
fi

if want final; then
  echo "== 7. Final file with the committed fusion weight and hub penalty (CPU) =="
  "$PYTHON_BIN" scripts/make_final.py --candidates "$A/candidates_test.json" \
    --rerank-scores "$A/scores_rerank_test.npy" --hardneg-scores "$A/scores_hardneg_test.npy" \
    --selection artifacts/experiments/memory_proxy.json --hub-penalty artifacts/hub_penalty.json --output-dir "$A/final"
  "$PYTHON_BIN" scripts/validate_submission.py "$A/final/2024320020_final.csv"
  echo "Kaggle file: $A/final/2024320020_final.csv"
fi
echo "run_ance.sh '$STAGE' finished."
