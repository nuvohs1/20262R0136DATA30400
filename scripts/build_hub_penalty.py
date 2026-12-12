"""Hub penalty for the final fusion, estimated from labelled training queries only (NumPy only).

Some products are "hubs": they look generic enough to land in the top 10 of many queries whose
answer is a different product. We count, for every product, how often it appears in a *wrong*
top-10 position of the final fused ranking (scripts/make_final.py, pair exp+ens) on the two
proxy splits (outputs/memory, model A, 4,000 tuning-slice + 4,000 validation queries). Both
splits are out of sample for model A, and the gold product of a query never counts against
itself, so a training product that is also a test answer is not penalised for being found.
The final score of a candidate is then lowered by
    lam * log(1 + count * 4000 / n_queries)
(the count is expressed per 4,000 queries so that the scale does not depend on how many
queries were counted).

lam is chosen on the proxy tuning slice with counts taken from the proxy validation split
(so the queries that are counted are never the queries that are scored); ties -> smaller lam.
The other direction (counts from tuning, scored on validation) is reported, not used for
selection. Test queries are not read.

Output: artifacts/hub_penalty.json (lam, per-product counts, selection record).
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from review_retrieval.common import read_json, sha256, write_json
from review_retrieval.rerank import row_zscore

LAMS = tuple(round(0.1 * i, 1) for i in range(11))
SCALE = 4000


def fused(split_dir, name, weight):
    c = read_json(split_dir / f"candidates_exp_{name}.json")
    first = np.asarray(c["first_stage_scores"], dtype=np.float64)
    ce = (row_zscore(np.load(split_dir / f"scores/rerank_exp_{name}.npy")) +
          row_zscore(np.load(split_dir / f"scores/hardneg_exp_{name}.npy"))) / 2
    return c, (1 - weight) * row_zscore(first) + weight * row_zscore(ce)


def wrong_top10(c, score, gold):
    counts = Counter()
    for q, row, s in zip(c["query_ids"], c["items"], score):
        for j in np.argsort(-s, kind="stable")[:10]:
            if row[j] != gold[q]:
                counts[row[j]] += 1
    return counts


def penalty(items, counts, n_queries, lam):
    x = np.array([[counts.get(it, 0) for it in row] for row in items], dtype=np.float64)
    return lam * np.log1p(x * SCALE / n_queries)


def recall(c, score, gold):
    order = np.argsort(-score, axis=1, kind="stable")[:, :10]
    return float(np.mean([gold[q] in {row[p] for p in pos} for q, row, pos in zip(c["query_ids"], c["items"], order)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "project_release")
    parser.add_argument("--memory-dir", type=Path, default=ROOT / "outputs/memory")
    parser.add_argument("--selection", type=Path, default=ROOT / "outputs/memory/submission/metrics.json",
                        help="Proxy selection record with the exp+ens fusion weight (committed copy: "
                             "artifacts/experiments/memory_proxy.json)")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/hub_penalty.json")
    args = parser.parse_args()

    gold = {q["query_id"]: q["item_id"] for q in read_json(args.data_dir / "train_gold.json")}
    weight = float(read_json(args.selection)["proxy_tuning"]["exp+ens"]["selected_weight"])
    tune_c, tune_s = fused(args.memory_dir, "proxy_tune", weight)
    val_c, val_s = fused(args.memory_dir, "proxy_validation", weight)
    if set(tune_c["query_ids"]) & set(val_c["query_ids"]):
        raise ValueError("Proxy splits overlap")
    tune_counts, val_counts = wrong_top10(tune_c, tune_s, gold), wrong_top10(val_c, val_s, gold)

    selection = {lam: recall(tune_c, tune_s - penalty(tune_c["items"], val_counts, len(val_c["query_ids"]), lam), gold)
                 for lam in LAMS}
    lam = max(LAMS, key=lambda l: (selection[l], -l))
    check = {l: recall(val_c, val_s - penalty(val_c["items"], tune_counts, len(tune_c["query_ids"]), l), gold)
             for l in LAMS}

    counts = tune_counts + val_counts
    n_queries = len(tune_c["query_ids"]) + len(val_c["query_ids"])
    write_json(args.output, {
        "rule": "lam by proxy-tuning Recall@10 with counts from proxy validation; ties -> smaller lam",
        "penalty": "lam * log(1 + count * 4000 / n_queries); count = wrong top-10 appearances (exp+ens at fusion_weight)",
        "lam": lam, "fusion_weight": weight, "n_queries": n_queries, "scale": SCALE,
        "proxy_tuning_recall_at_10": {str(l): v for l, v in selection.items()},
        "proxy_validation_recall_at_10": {str(l): v for l, v in check.items()},
        "train_gold_sha256": sha256(args.data_dir / "train_gold.json"),
        "counts": dict(sorted(counts.items())),
    })
    print(f"selected lam {lam}: proxy tuning {selection[0.0]:.4f} -> {selection[lam]:.4f}, "
          f"proxy validation {check[0.0]:.4f} -> {check[lam]:.4f}; {len(counts):,} products counted", flush=True)


if __name__ == "__main__":
    main()
