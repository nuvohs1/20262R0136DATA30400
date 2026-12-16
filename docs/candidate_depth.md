# Candidate depth check: 50 or 100 candidates?

## Why

The cross-encoders can only promote products that the first stage puts into the candidate list.
With 50 candidates, about 12% of validation answers are not in the list at all (`docs/reranking.md`),
and going from 30 to 50 candidates added 6.3 points of candidate recall. Before spending GPU time
on scoring 100 candidates per test query, this check measures, on training queries only, how
many more answers a list of 100 would contain.

## Method

`run_depth.sh` (Colab notebook `notebooks/depth_colab.ipynb`):

1. Train a development bi-encoder with the recipe of model A: the 12,000 development queries,
   BM25 negatives `outputs/ltr/negatives_dev.json` (the same file as model A, checked by SHA-256),
   epoch chosen on the tuning slice. Training stops after epoch 3, the epoch model A selected.
   The original model A weights are not available any more, so this is a re-run of that model.
2. Encode the catalog and the training reviews with it.
3. `scripts/candidate_depth.py` builds the first stage of `scripts/make_candidates.py`
   (BM25 v2 metadata only, RSJ from the other development queries, + 3 z(dense)) and compares
   three lists on the tuning slice and the validation split:
   - `hybrid_50`: the current candidates;
   - `hybrid_100`: the top 100 of the same score;
   - `mixed_100`: the hybrid top 50, then products taken alternately from the BM25-only and the
     dense-only rankings until there are 100.

Decision rule, fixed before the run: deeper candidates are pursued only if the better 100-list
adds at least 4 points of candidate recall over `hybrid_50` on the tuning slice. Otherwise the
final pipeline stays as it is.

## Results

Development bi-encoder re-run on a free Colab Tesla T4 (torch 2.10.0+cu128, transformers 5.20.2): tuning-slice
dense Recall@10 0.3475, 0.4358, 0.4488 after epochs 1-3 (epoch 3 selected; the original model A: 0.361,
0.426, 0.445). The hybrid top 50 matches the earlier record (tuning 0.8738 vs 0.8755, validation 0.8788 vs 0.8790).

| Candidate recall | Tuning slice | Validation |
| --- | --- | --- |
| hybrid_50 (current) | 0.8738 | 0.8788 |
| hybrid_100 | **0.9348** (+6.1) | **0.9348** (+5.6) |
| mixed_100 | 0.9180 (+4.4) | 0.9220 (+4.3) |
| answers missing from hybrid_50 | 505 | 485 |
| recovered by hybrid_100 / mixed_100 | 244 / 177 | 224 / 173 |
| BM25 alone @50 / @100 | 0.7923 / 0.8718 | 0.7978 / 0.8730 |
| dense alone @50 / @100 | 0.7275 / 0.8398 | 0.7373 / 0.8445 |

The hybrid ranking itself is the better way to fill the extra 50 places; taking products from the single
retrievers recovers fewer answers. hybrid_100 passes the decision rule (+6.1 points on the tuning slice).

## Step 2: 100 test candidates

`run_deep.sh` (Colab notebook `notebooks/deep_colab.ipynb`, `scripts/extend_candidates.py`):

1. Encode the test reviews with LTR model B.
2. Recompute the final first stage for each test query, keep the 50 submitted candidates first (with their
   submitted first-stage scores) and add the next 50 products of the same ranking.
3. Score only the 50 added candidates with the two final cross-encoders.
4. Fuse with the committed settings (w 0.5, hub penalty λ 0.3). The per-query z-scores take their mean and
   standard deviation from the 50 submitted candidates (`make_final.py --zscore-depth 50`). Normalising
   over all 100 would change the scale of the submitted candidates and therefore the meaning of w: in a
   dry run where every added candidate scored very low, normalising over 100 changed all but 30 of the
   19,858 rows, while `--zscore-depth 50` reproduced the submitted file exactly.

The development cross-encoders are not available, so the reranked effect cannot be measured locally; the
file is compared with the final file through its public Kaggle score, as in `docs/ance_round2.md`.

Kaggle result: **0.77520** (50 candidates: 0.77429). 2,260 of the 19,858 rows changed; in them 3,082 top-10
places went to added candidates (45 of them at rank 1). This is the final file (`artifacts/experiments/final_deep.json`).

Reproduction: `run_all.sh` builds the 100 candidates and scores the added 50 in both modes. The 50 added candidates
were scored on a T4, the rest on an L4. On 819,143 (query, product) pairs scored on both GPUs, the cross-encoder
scores differ by 0.001 on average (0.008 at the 99th percentile). The quick-mode check therefore compares the file row
by row with `artifacts/experiments/final_deep_rows.txt` and accepts it when at least 99.5% of the rows are identical;
in a simulation with GPU-sized score differences, 99.93% of the rows stayed identical.
