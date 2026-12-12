# Hub penalty

## Why

After reranking, about half of the proxy-validation misses still have the correct product among the 50 candidates. Some wrong products show up in the top 10 of many queries: they are generic enough to match almost any query of their type. These are "hubs". A product that was wrongly ranked in the top 10 of many training queries is likely to be wrong for a new query too.

Two other ideas were checked first and did not help (proxy validation, final fusion unchanged otherwise):

- Adding the BM25 review-to-review score directly to the final score: 0.6042 → 0.6018. On the proxy, review-to-review matching alone ranks the correct product first for only 8.9% of the queries whose product has labelled reviews (top 10: 26%).
- The dense labelled-review bonus (`docs/memory_proxy.md`) was already rejected.

## Method

`scripts/build_hub_penalty.py` (NumPy only, training data only):

1. Rank the two proxy splits with the final fusion (`exp + ens`, w 0.5; model A, out of sample).
2. For every product, count how often it appears in a top-10 position of a query whose correct product is a different one. A query's own correct product never counts, so a training product that is also a test answer is not penalised for being found.
3. Final score of a candidate: `(1 - w) z(stage 1) + w z(stage 2) - lam * log(1 + count * 4000 / n_queries)`.
4. `lam` is chosen on the proxy tuning slice with counts taken from the proxy validation split, so the counted queries are never the scored ones. Ties go to the smaller `lam`. For test, the counts from both splits (8,000 queries) are used, scaled to 4,000 queries.

No test query is read. The record is `artifacts/hub_penalty.json` (32,974 products with a non-zero count).

## Results

| lam | Proxy tuning R@10 (counts from validation) | Proxy validation R@10 (counts from tuning) |
| --- | --- | --- |
| 0 (exp + ens) | 0.5923 | 0.6042 |
| 0.1 | 0.5935 | 0.6052 |
| 0.2 | 0.5952 | 0.6090 |
| **0.3 (selected)** | **0.5958** | **0.6132** |
| 0.4 | 0.5952 | 0.6135 |
| 0.6 | 0.5925 | 0.6115 |
| 1.0 | 0.5855 | 0.6050 |

The selected `lam` was fixed before the test file was written. Kaggle public Recall@10: **0.77429** (exp + ens without the penalty: 0.77188). The test file differs from the earlier final file in the top-10 set of 12,459 rows, mostly at the 10th position, and in the top 1 of 1,744 rows.

## Run

```bash
python scripts/build_hub_penalty.py --selection artifacts/experiments/memory_proxy.json   # needs outputs/memory (run_memory.sh)
python scripts/make_final.py --hub-penalty artifacts/hub_penalty.json
```

`bash run_all.sh quick` uses the committed `artifacts/hub_penalty.json`; `bash run_all.sh full` rebuilds it as `outputs/hub_penalty.json` after `run_memory.sh`.
