"""Extend the final test candidates from 50 to 100 per query (NumPy only; docs/candidate_depth.md).

  build   : recompute the final first stage (BM25 v2 + labelled-review expansion from all 20,000
            training queries + 3 z(LTR model B), as scripts/make_candidates.py does for test), keep
            the 50 submitted candidates of each query first (with their submitted first-stage scores),
            and add the next products of that ranking until there are 100. Writes
              <out>/candidates_test100.json   all 100 candidates with recomputed first-stage scores
              <out>/candidates_test_extra.json  only the 50 added ones (for the cross-encoders)
  combine : join the cross-encoder scores of the 50 submitted candidates (already scored) and of
            the 50 added ones into (queries, 100) arrays in the order of candidates_test100.json.

The depth and every other setting were fixed before any test file was built: 100 from the
candidate check on the tuning slice; alpha, w and the hub penalty from the earlier selections.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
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
from run_bm25_v2 import CONFIG as BM25_CONFIG, with_expansion

_W = {}


def _init(retriever, catalog, alpha, depth):
    _W.update(retriever=retriever, catalog=catalog.astype(np.float32), alpha=alpha, depth=depth)


def _extend(batch):
    out = []
    for reviews, embeddings, base in batch:
        dense = (_W["catalog"] @ embeddings.astype(np.float32).T).mean(axis=1)
        scores = _W["retriever"].scores(reviews) + _W["alpha"] * zscore(dense)
        ranked = top_k(scores, _W["depth"] + len(base))
        base_set = set(base)
        extra = [int(i) for i in ranked if int(i) not in base_set][:_W["depth"] - len(base)]
        new_top = set(int(i) for i in ranked[:len(base)])
        out.append((extra, [round(float(scores[i]), 5) for i in list(base) + extra], len(base_set & new_top)))  # base scores: check only
    return out


def build(args):
    base = read_json(args.base)
    if base["split"] != "test" or base["test_queries_sha256"] != sha256(args.data_dir / "test_queries.json"):
        raise ValueError("Base candidates must be the test candidates of the current test_queries.json")
    catalog = sorted(read_json(args.data_dir / "catalog.json"), key=lambda p: p["item_id"])
    item_ids = [p["item_id"] for p in catalog]
    position = {item: n for n, item in enumerate(item_ids)}
    train = read_json(args.data_dir / "train_gold.json")
    test = {q["query_id"]: q for q in read_json(args.data_dir / "test_queries.json")}
    test_order = list(test)
    _, (catalog_emb, test_emb) = load_embeddings(args.test_embeddings, ("catalog", "test_reviews"),
                                                 ("catalog.json", "test_queries.json"), args.data_dir)
    test_emb = test_emb.reshape(len(test_order), 5, -1)
    row = {q: n for n, q in enumerate(test_order)}
    alpha = float(read_json(args.alpha_from)["selected_alpha"])
    if float(base["first_stage"]["alpha"]) != alpha:
        raise ValueError("Base candidates used a different alpha")

    stem = BM25_CONFIG["stem"]
    print("Tokenizing...", flush=True)
    retriever = Retriever(with_expansion(BM25_CONFIG), item_ids, [product_field_tokens(p, stem) for p in catalog])
    retriever.learn([(q["item_id"], review_token_lists(q, stem)) for q in train])
    items = [(review_token_lists(test[q], stem), test_emb[row[q]], [position[i] for i in its])
             for q, its in zip(base["query_ids"], base["items"])]
    batches = [items[i:i + 64] for i in range(0, len(items), 64)]
    start, result = time.perf_counter(), []
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(retriever, catalog_emb, alpha, args.depth)) as ex:
        for n, part in enumerate(ex.map(_extend, batches)):
            result.extend(part)
            if n % 50 == 0:
                print(f"  {len(result):,}/{len(items):,} queries ({time.perf_counter() - start:.0f}s)", flush=True)

    full_items = [its + [item_ids[i] for i in extra] for its, (extra, _, _) in zip(base["items"], result)]
    if any(len(r) != args.depth or len(set(r)) != args.depth for r in full_items):
        raise ValueError("Every query must have exactly --depth distinct candidates")
    k = len(base["items"][0])
    agreement = float(np.mean([same for _, _, same in result])) / k
    # The submitted candidates keep their submitted first-stage scores, so that adding candidates the
    # cross-encoders reject leaves the submitted ranking unchanged. The recomputed scores only check them.
    drift = float(max(np.max(np.abs(np.asarray(s[:k]) - np.asarray(old))) for (_, s, _), old in zip(result, base["first_stage_scores"])))
    scores = [list(old) + s[k:] for (_, s, _), old in zip(result, base["first_stage_scores"])]
    first_stage = dict(base["first_stage"], depth=args.depth, dense=args.test_embeddings.name,
                       extension="the 50 submitted candidates first, then the next products of the recomputed ranking")
    common = {"split": "test", "query_ids": base["query_ids"], "test_queries_sha256": base["test_queries_sha256"]}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "candidates_test100.json", {
        **common, "items": full_items, "first_stage_scores": scores, "first_stage": first_stage,
        "base_candidates_sha256": sha256(args.base), "base_top50_agreement": agreement,
        "base_score_max_abs_difference": drift})
    write_json(args.output_dir / "candidates_test_extra.json", {
        **common, "items": [r[k:] for r in full_items], "first_stage_scores": [s[k:] for s in scores],
        "first_stage": first_stage})
    print(f"Saved {args.output_dir}/candidates_test100.json; share of submitted candidates also in the recomputed "
          f"top {k}: {agreement:.4f}; largest change of a submitted first-stage score: {drift:.5f}", flush=True)


def combine(args):
    full = read_json(args.output_dir / "candidates_test100.json")
    k = len(full["items"][0]) - len(read_json(args.output_dir / "candidates_test_extra.json")["items"][0])
    for model in ("rerank", "hardneg"):
        old = np.load(args.base_scores.format(model=model))
        extra = np.load(args.output_dir / f"scores_{model}_extra.npy")
        if old.shape != (len(full["items"]), k) or extra.shape != (len(full["items"]), len(full["items"][0]) - k):
            raise ValueError(f"Score shapes do not match: {old.shape}, {extra.shape}")
        np.save(args.output_dir / f"scores_{model}_test100.npy", np.concatenate([old, extra], axis=1))
    print(f"Saved {args.output_dir}/scores_*_test100.npy", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("build", "combine"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "project_release")
    parser.add_argument("--base", type=Path, default=ROOT / "outputs/rerank/candidates_test.json",
                        help="The 50 test candidates per query of the final pipeline")
    parser.add_argument("--base-scores", default=str(ROOT / "outputs/{model}/ce-full/scores_test.npy"),
                        help="Cross-encoder scores of the base candidates; {model} is rerank or hardneg")
    parser.add_argument("--test-embeddings", type=Path, default=ROOT / "outputs/dense/bert-ltr-full")
    parser.add_argument("--alpha-from", type=Path, default=ROOT / "artifacts/experiments/ltr_bert.json")
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/deep")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    np.seterr(all="ignore")
    build(args) if args.mode == "build" else combine(args)


if __name__ == "__main__":
    main()
