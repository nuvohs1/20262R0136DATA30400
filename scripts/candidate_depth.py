"""How many more correct products would a deeper candidate list contain? (NumPy only, training data only)

Measures candidate recall on the 4,000-query tuning slice (decision) and the 4,000 held-out
validation queries (report), with exactly the first stage of scripts/make_candidates.py
(BM25 v2 metadata only, RSJ from the other development queries, + alpha * z(LTR model A)):

  hybrid_50      the current candidate list (top 50 of the hybrid score)
  hybrid_100     the top 100 of the same hybrid score
  mixed_100      the hybrid top 50, then products taken alternately from the BM25-only and the
                 dense-only rankings (skipping duplicates) until there are 100

Reported per list: candidate recall, and how many of the queries whose answer is missing from
hybrid_50 it recovers. Also: the recall of BM25 alone and dense alone at 50 and 100.
Only training queries are read; nothing is written about test queries.

Output: outputs/depth/candidate_depth.json (numbers only, no review text).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from make_candidates import load_embeddings
from review_retrieval.bm25_v2 import Retriever, zscore
from review_retrieval.common import read_json, sha256, write_json
from review_retrieval.sparse_bm25 import product_field_tokens, review_token_lists, top_k
from run_bm25_v2 import CONFIG as BM25_CONFIG, without_expansion

DEPTH = 100
_W = {}


def _init(retriever, catalog, alpha):
    _W.update(retriever=retriever, catalog=catalog.astype(np.float32), alpha=alpha)


def rank_of(order, gold):
    hits = np.flatnonzero(np.asarray(order) == gold)
    return int(hits[0]) + 1 if len(hits) else 0  # 1-based rank, 0 = not in the list


def mixed(hybrid, bm25, dense, keep=50, depth=DEPTH):
    out, seen = list(hybrid[:keep]), set(hybrid[:keep])
    sources, pos = (list(bm25), list(dense)), [0, 0]
    turn = 0
    while len(out) < depth and (pos[0] < len(sources[0]) or pos[1] < len(sources[1])):
        src = sources[turn]
        while pos[turn] < len(src) and src[pos[turn]] in seen:
            pos[turn] += 1
        if pos[turn] < len(src):
            out.append(src[pos[turn]])
            seen.add(src[pos[turn]])
            pos[turn] += 1
        turn = 1 - turn
    return out


def _measure(batch):
    out = []
    for reviews, embeddings, gold in batch:
        dense = (_W["catalog"] @ embeddings.astype(np.float32).T).mean(axis=1)
        bm25 = _W["retriever"].scores(reviews)
        hybrid = top_k(bm25 + _W["alpha"] * zscore(dense), DEPTH)
        b, d = top_k(bm25, DEPTH), top_k(dense, DEPTH)
        out.append({"hybrid": rank_of(hybrid, gold), "bm25": rank_of(b, gold), "dense": rank_of(d, gold),
                    "mixed": rank_of(mixed(hybrid, b, d), gold)})
    return out


def summarise(ranks):
    n = len(ranks)
    r = {k: np.array([x[k] for x in ranks]) for k in ranks[0]}
    within = lambda a, k: float(np.mean((a > 0) & (a <= k)))
    missed = (r["hybrid"] == 0) | (r["hybrid"] > 50)
    return {
        "queries": n,
        "hybrid_recall": {str(k): within(r["hybrid"], k) for k in (10, 20, 30, 50, 60, 70, 80, 90, 100)},
        "mixed_100_recall": within(r["mixed"], 100),
        "bm25_recall": {str(k): within(r["bm25"], k) for k in (50, 100)},
        "dense_recall": {str(k): within(r["dense"], k) for k in (50, 100)},
        "missed_by_hybrid_50": int(missed.sum()),
        "recovered_by_hybrid_100": int((missed & (r["hybrid"] > 0)).sum()),
        "recovered_by_mixed_100": int((missed & (r["mixed"] > 0)).sum()),
        "hybrid_rank_51_100_histogram": {f"{a}-{a + 9}": int(((r["hybrid"] >= a) & (r["hybrid"] <= a + 9)).sum())
                                         for a in range(51, 101, 10)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "project_release")
    parser.add_argument("--split", type=Path, default=ROOT / "artifacts/dev_split.json")
    parser.add_argument("--dev-embeddings", type=Path, default=ROOT / "outputs/dense/bert-ltr-dev")
    parser.add_argument("--alpha-from", type=Path, default=ROOT / "artifacts/experiments/ltr_bert.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/depth/candidate_depth.json")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    np.seterr(all="ignore")
    alpha = float(read_json(args.alpha_from)["selected_alpha"])

    catalog = sorted(read_json(args.data_dir / "catalog.json"), key=lambda p: p["item_id"])
    train = read_json(args.data_dir / "train_gold.json")
    split = read_json(args.split)
    if sha256(args.data_dir / "train_gold.json") != split["source_sha256"]:
        raise ValueError("Training data does not match the fixed split fingerprint")
    item_ids = [p["item_id"] for p in catalog]
    position = {item: n for n, item in enumerate(item_ids)}
    by_id = {q["query_id"]: q for q in train}
    row = {q["query_id"]: n for n, q in enumerate(train)}
    fit_ids, valid_ids = split["train_query_ids"], split["validation_query_ids"]
    tune_ids = sorted(random.Random(42).sample(sorted(fit_ids), 4000))  # as in make_candidates.py
    rest_ids = sorted(set(fit_ids) - set(tune_ids))

    eligibility, (catalog_emb, train_emb) = load_embeddings(
        args.dev_embeddings, ("catalog", "train_reviews"), ("catalog.json", "train_gold.json"), args.data_dir)
    if eligibility["kind"] != "fine-tuned checkpoint" or eligibility["provenance"].get("negatives_set") != "dev":
        raise ValueError("Tuning/validation candidates must use the development model (model A)")
    train_emb = train_emb.reshape(len(train), 5, -1)

    stem = BM25_CONFIG["stem"]
    print("Tokenizing...", flush=True)
    retriever = Retriever(without_expansion(BM25_CONFIG), item_ids, [product_field_tokens(p, stem) for p in catalog])
    tokens = {q["query_id"]: review_token_lists(q, stem) for q in train}

    result = {"first_stage": {"bm25": "v2 metadata only", "dense": args.dev_embeddings.name, "alpha": alpha},
              "dense_provenance": eligibility["provenance"], "train_gold_sha256": split["source_sha256"]}
    for name, ids, rsj_ids in (("tuning_slice", tune_ids, rest_ids), ("validation", valid_ids, fit_ids)):
        start = time.perf_counter()
        retriever.learn([(by_id[q]["item_id"], tokens[q]) for q in rsj_ids])
        items = [(tokens[q], train_emb[row[q]], position[by_id[q]["item_id"]]) for q in ids]
        batches = [items[i:i + 64] for i in range(0, len(items), 64)]
        ranks = []
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(retriever, catalog_emb, alpha)) as ex:
            for part in ex.map(_measure, batches):
                ranks.extend(part)
        result[name] = summarise(ranks)
        s = result[name]
        print(f"  {name}: hybrid@50 {s['hybrid_recall']['50']:.4f}, hybrid@100 {s['hybrid_recall']['100']:.4f}, "
              f"mixed@100 {s['mixed_100_recall']:.4f}; missed by hybrid@50 {s['missed_by_hybrid_50']}, recovered "
              f"{s['recovered_by_hybrid_100']} (hybrid) / {s['recovered_by_mixed_100']} (mixed) "
              f"({time.perf_counter() - start:.0f}s)", flush=True)
    write_json(args.output, result)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
