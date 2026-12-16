"""Write the final Kaggle file (NumPy only).

Final pipeline (docs/final_selection.md):
  stage 1: BM25 v2 with labelled-review expansion + 3 * z(LTR BERT model B), top 50 per query
           (scripts/make_candidates.py -> outputs/rerank/candidates_test.json), then extended to 100
           with the next 50 products of the same ranking (scripts/extend_candidates.py -> outputs/deep/)
  stage 2: two BERT cross-encoders (model B), trained with BM25 negatives (rerank) and with
           hybrid negatives (hardneg), averaged as (z(rerank) + z(hardneg)) / 2 per query
  fusion : (1 - w) * z(stage 1) + w * z(stage 2) - lam * log(1 + hub count), where each row's z-scores
           take their mean and std from the first 50 candidates (--zscore-depth 50)

w was chosen on the proxy tuning slice (training data only, scripts/run_memory_eval.py, pair
"exp+ens"). A full run reads it from outputs/memory/submission/metrics.json; the quick run reads
the committed record artifacts/experiments/memory_proxy.json. The hub penalty (lam and the
per-product counts of wrong top-10 appearances on the proxy splits) comes from
scripts/build_hub_penalty.py: artifacts/hub_penalty.json in quick mode, outputs/hub_penalty.json
in full mode. No setting is read from test data.

Submitted files: with --hub-penalty and --zscore-depth 50 on the 100 candidates of
scripts/extend_candidates.py, the final file (Kaggle 0.77520, artifacts/experiments/final_deep.json;
--require-match accepts it when at least 99.5% of the rows are identical, because the 50 added
candidates were computed on another GPU); with --hub-penalty on 50 candidates, the previous final file
(Kaggle 0.77429, final_hub.json); without either, the earlier exp+ens file (Kaggle 0.77188).
"""

import argparse
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from review_retrieval.common import read_json, sha256, write_json, write_submission
from review_retrieval.rerank import rerank_positions, row_zscore

PAIR = "exp+ens"


def row_fingerprint(ids):
    return __import__("hashlib").sha256(",".join(ids).encode()).hexdigest()[:12]


def row_match(query_ids, lists, fingerprint_file):
    """Share of rows whose 10 IDs (in order) equal those of the submitted file, by fingerprint."""
    ref = dict(line.split() for line in Path(fingerprint_file).read_text(encoding="utf-8").splitlines())
    return sum(ref.get(q) == row_fingerprint(ids) for q, ids in zip(query_ids, lists)) / len(query_ids)


def zscore_on(x, depth=None):
    """Row z-scores with mean and std taken from the first `depth` columns (all columns when None).
    With 100 candidates and depth 50, the 50 submitted candidates keep exactly their earlier scale."""
    x = np.asarray(x, dtype=np.float64)
    if depth is None:
        return row_zscore(x)
    ref = x[:, :depth]
    mean, std = ref.mean(axis=1, keepdims=True), ref.std(axis=1, keepdims=True)
    return np.divide(x - mean, std, out=np.zeros_like(x), where=std > 0)


def ensemble_ranking(items, first_stage_scores, rerank_scores, hardneg_scores, weight, hub=None, zscore_depth=None):
    z = lambda x: zscore_on(x, zscore_depth)
    stage2 = (z(rerank_scores) + z(hardneg_scores)) / 2
    if hub is None and zscore_depth is None:
        order = rerank_positions(np.asarray(first_stage_scores), stage2, weight)
    elif hub is None:
        final = (1.0 - weight) * z(first_stage_scores) + weight * z(stage2)
        order = np.argsort(-final, axis=1, kind="stable")[:, :10]
    else:  # optional hub penalty (scripts/build_hub_penalty.py), estimated from training queries only
        counts, scale = hub["counts"], hub["scale"] / hub["n_queries"]
        x = np.array([[counts.get(it, 0) for it in row] for row in items], dtype=np.float64)
        final = (1.0 - weight) * z(first_stage_scores) + weight * z(stage2)
        order = np.argsort(-(final - hub["lam"] * np.log1p(x * scale)), axis=1, kind="stable")[:, :10]
    return [[row[p] for p in pos] for row, pos in zip(items, order)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "project_release")
    parser.add_argument("--candidates", type=Path, default=ROOT / "outputs/rerank/candidates_test.json")
    parser.add_argument("--rerank-scores", type=Path, default=ROOT / "outputs/rerank/ce-full/scores_test.npy")
    parser.add_argument("--hardneg-scores", type=Path, default=ROOT / "outputs/hardneg/ce-full/scores_test.npy")
    parser.add_argument("--selection", type=Path, default=ROOT / "outputs/memory/submission/metrics.json",
                        help="Proxy selection record with proxy_tuning['exp+ens']['selected_weight']")
    parser.add_argument("--reference", type=Path, default=ROOT / "artifacts/experiments/memory_proxy.json",
                        help="Committed record with the SHA-256 of the submitted file")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/final")
    parser.add_argument("--student-id", default="2024320020")
    parser.add_argument("--hub-penalty", type=Path,
                        help="Optional hub-penalty record (artifacts/hub_penalty.json); omitted = the submitted 0.77188 file")
    parser.add_argument("--zscore-depth", type=int,
                        help="Take each row's z-score mean/std from its first N candidates (100 candidates: 50)")
    parser.add_argument("--require-match", action="store_true",
                        help="Exit with an error if the file differs from the submitted one (quick mode)")
    args = parser.parse_args()
    if not args.student_id.isalnum():
        parser.error("--student-id must be alphanumeric")

    cands = read_json(args.candidates)
    if cands["split"] != "test" or cands.get("test_queries_sha256") != sha256(args.data_dir / "test_queries.json"):
        raise ValueError("Candidates must be the test candidates built from the current test_queries.json")
    rerank, hardneg = np.load(args.rerank_scores), np.load(args.hardneg_scores)
    shape = (len(cands["items"]), len(cands["items"][0]))
    if rerank.shape != shape or hardneg.shape != shape:
        raise ValueError(f"Score shapes {rerank.shape}, {hardneg.shape} do not match candidates {shape}")
    weight = float(read_json(args.selection)["proxy_tuning"][PAIR]["selected_weight"])

    catalog_ids = sorted(p["item_id"] for p in read_json(args.data_dir / "catalog.json"))
    hub = read_json(args.hub_penalty) if args.hub_penalty else None
    lists = ensemble_ranking(cands["items"], cands["first_stage_scores"], rerank, hardneg, weight, hub, args.zscore_depth)
    path = args.output_dir / f"{args.student_id}_final.csv"
    check = write_submission(path, cands["query_ids"], lists, catalog_ids)
    record = None
    if hub and args.zscore_depth:  # the final file: 100 candidates (artifacts/experiments/final_deep.json)
        record = read_json(ROOT / "artifacts/experiments/final_deep.json")
        reference, kaggle = record["test_csv"]["sha256"], record["kaggle_public_recall_at_10"]
    elif hub:
        record = read_json(ROOT / "artifacts/experiments/final_hub.json")
        reference, kaggle = record["test_csv"]["sha256"], record["kaggle_public_recall_at_10"]
    else:
        reference = read_json(args.reference)["test_csv"][PAIR]["sha256"] if args.reference.exists() else None
        kaggle = 0.77188
    same = check["sha256"] == reference
    rows_same = None
    if record and "row_fingerprints" in record:
        rows_same = 1.0 if same else row_match(cands["query_ids"], lists, ROOT / record["row_fingerprints"].split()[0])
    write_json(args.output_dir / "metrics.json", {
        "method": f"BM25 v2 + review expansion + {cands['first_stage']['alpha']}*z(LTR BERT) top {shape[1]} -> mean of two BERT cross-encoders, fused with w"
                  + (", minus the hub penalty" if hub else ""),
        "pair": PAIR, "weight": weight, "weight_source": str(args.selection.relative_to(ROOT) if args.selection.is_relative_to(ROOT) else args.selection),
        "hub_penalty_lam": hub["lam"] if hub else None, "zscore_depth": args.zscore_depth,
        "first_stage": cands["first_stage"], "test_csv": check,
        "reference_sha256": reference, "matches_submitted_file": same, "rows_identical_to_submitted": rows_same,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    })
    print(f"Final file: {path} ({check})", flush=True)
    if reference:
        print(f"Matches the submitted file (Kaggle {kaggle})." if same else
              "SHA-256 differs from the submitted file. GPU kernels can reorder near-tied scores; "
              "the row differences are listed by scripts/compare_submissions.py.", flush=True)
    if rows_same is not None and not same:
        print(f"Rows identical to the submitted file: {rows_same:.4%} (required: {record['min_row_match']:.1%}; "
              f"{record['min_row_match_reason']})", flush=True)
    tolerated = rows_same is not None and rows_same >= record["min_row_match"]
    if args.require_match and not same and not tolerated:
        try:
            import torch
            used = f"torch {torch.__version__}"
        except ImportError:
            used = "torch not importable"
        raise SystemExit(f"FAILED: the reproduced file is not identical to the submitted file ({used}; "
                         "the verified run used torch 2.10.0+cu128, numpy 2.2.6, transformers 5.20.2).")


if __name__ == "__main__":
    main()
