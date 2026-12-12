# Second-round bi-encoder with hybrid hard negatives

## Why

Half of the remaining proxy-validation misses never reach the 50 candidates (`docs/hub_penalty.md`), and the fine-tuned bi-encoder is the weakest first-stage component (validation Recall@10 0.4568 alone). Model B was trained with negatives from BM25 only. A second round trains the same recipe with negatives taken from the hybrid ranking that model B itself helps to produce. These negatives are products that look similar to the correct one in meaning as well as in wording, which is what the first stage has to separate (the same idea as ANCE: Xiong et al., ICLR 2021).

## Method

`run_ance.sh` (Colab notebook `notebooks/ance_colab.ipynb`):

1. Encode the catalog and the training reviews with LTR model B.
2. For each of the 20,000 training queries, rank the catalog with BM25 v2 (no review expansion, so a query cannot find itself through its own reviews) + 3 z(model B), and keep the top 50 products other than the correct one (`scripts/mine_hybrid_negatives.py --sets full`).
3. Train a new bi-encoder from `bert-base-uncased` with exactly the recipe of model B (listwise softmax, τ 0.05, batch 32, 3 hard negatives per query drawn from the top 30, lr 2e-5, schedule of 4 epochs stopped after epoch 3, seed 42). Only the negatives change.
4. Encode the catalog and the test reviews with the new model.
5. Build the test candidates as before: BM25 v2 + review expansion + 3 z(new model), top 50.
6. Score them with the two existing cross-encoders (model B).
7. Fuse with the committed settings (w 0.5, hub penalty λ 0.3).

All settings are inherited from the earlier selections on training data (α = 3, epoch 3, w = 0.5, λ = 0.3). Nothing is chosen on test data. The development model A of the first round is not available any more, so this round has no development model and no local validation score; the comparison with the previous final file is the public Kaggle score of a file fixed before submission.

Training and cross-encoder scoring save their state regularly and continue after an interruption (`<output-dir>/resume/`, `scores_*.partial.npz`).

## Results

Run on a free Colab Tesla T4 (Python 3.13.18, torch 2.10.0+cu128, transformers 5.20.2).

| | Value |
|---|---|
| Hybrid ranking used for mining, Recall@10 on the 20,000 training queries | 0.79115 |
| Training loss by epoch (1, 2, 3) | 1.762, 1.197, 0.943 |
| Test file SHA-256 | `a114d7b0011bf1339fc9fdccc017cf31fd78534b512e86cba448045e9bbe1d05` |
| Same top-1 product as the final file | 16,468 of 19,858 queries |
| Mean overlap of the top 10 with the final file | 8.35 products |
| Kaggle public Recall@10 | **0.76815** (final file: 0.77429) |

The second round is worse than the final file by 0.61 points, so it was not adopted and the final pipeline is unchanged. A likely reason: negatives taken from the hybrid ranking of model B are closer to the correct product than BM25 negatives, and some of them are probably products that are also correct answers in practice (false negatives), which pushes the new model away from good matches. The scripts are kept so that the experiment can be repeated (`run_ance.sh`).
