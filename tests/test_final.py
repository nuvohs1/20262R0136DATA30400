from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

try:
    import numpy as np
    from make_final import ensemble_ranking, row_fingerprint, row_match, zscore_on
except ImportError:  # NumPy unavailable
    np = None
from compare_submissions import compare


@unittest.skipIf(np is None, "NumPy is required")
class FinalTest(unittest.TestCase):
    def test_weight_zero_keeps_first_stage_order(self):
        items = [[f"P{i}" for i in range(12)]]
        first = [list(range(12, 0, -1))]
        a = np.arange(12, dtype=float)[None]
        self.assertEqual(ensemble_ranking(items, first, a, a, 0.0)[0], items[0][:10])

    def test_ensemble_is_mean_of_zscores(self):
        items = [[f"P{i}" for i in range(12)]]
        first = [[0.0] * 12]
        rerank = np.arange(12, dtype=float)[None]        # prefers P11
        hardneg = 100 * np.arange(12, dtype=float)[None]  # same order, other scale
        self.assertEqual(ensemble_ranking(items, first, rerank, hardneg, 1.0)[0][0], "P11")
        hardneg = -1000 * np.arange(12, dtype=float)[None]  # exact opposite -> z-scores cancel
        self.assertEqual(ensemble_ranking(items, first, rerank, hardneg, 1.0)[0], items[0][:10])

    def test_hub_penalty_demotes_frequent_wrong_products(self):
        items = [[f"P{i}" for i in range(12)]]
        first = [list(range(12, 0, -1))]  # P0 first
        a = np.zeros((1, 12))
        no_hub = {"lam": 0.0, "scale": 4000, "n_queries": 4000, "counts": {"P0": 50}}
        self.assertEqual(ensemble_ranking(items, first, a, a, 0.0, no_hub), ensemble_ranking(items, first, a, a, 0.0))
        hub = {**no_hub, "lam": 1.0}
        ranked = ensemble_ranking(items, first, a, a, 0.0, hub)[0]
        self.assertNotEqual(ranked[0], "P0")
        self.assertEqual(len(set(ranked)), 10)

    def test_zscore_depth_keeps_the_first_candidates_unchanged(self):
        rng = np.random.default_rng(0)
        first, ce = rng.normal(size=(3, 50)), rng.normal(size=(3, 50))
        items = [[f"P{i}" for i in range(100)] for _ in range(3)]
        low = np.full((3, 50), -50.0)
        base = ensemble_ranking([r[:50] for r in items], first, ce, ce, 0.5)
        deep = ensemble_ranking(items, np.hstack([first, low]), np.hstack([ce, low]), np.hstack([ce, low]), 0.5, zscore_depth=50)
        self.assertEqual(base, deep)  # added candidates the models reject change nothing
        np.testing.assert_allclose(zscore_on(first, 50), zscore_on(first))

    def test_row_match_counts_identical_rows(self):
        import tempfile
        lists = [["A", "B"], ["C", "D"], ["E", "F"], ["G", "H"]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.txt"
            path.write_text("".join(f"Q{i} {row_fingerprint(r)}\n" for i, r in enumerate(lists)), encoding="utf-8")
            self.assertEqual(row_match(["Q0", "Q1", "Q2", "Q3"], lists, path), 1.0)
            self.assertEqual(row_match(["Q0", "Q1", "Q2", "Q3"], lists[:3] + [["H", "G"]], path), 0.75)


class CompareTest(unittest.TestCase):
    def test_compare_counts(self):
        a = {"Q1": ["A", "B"], "Q2": ["C", "D"]}
        b = {"Q1": ["A", "B"], "Q2": ["D", "C"]}
        self.assertEqual(compare(a, b), {"rows": 2, "same_order": 1, "same_set": 2, "same_top1": 1})


if __name__ == "__main__":
    unittest.main()
