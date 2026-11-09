"""Small CPU-only checks for post-hoc accounting; no training or cached data."""
import importlib.util
from pathlib import Path
import unittest

import torch

_SCRIPT = Path(__file__).resolve().parents[1] / "tools/analyze_budget_tracking_pilot.py"
_SPEC = importlib.util.spec_from_file_location("bt_posthoc", _SCRIPT)
analysis = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(analysis)


class AnalysisTests(unittest.TestCase):
    def test_error_accounting_and_all_classes(self):
        y = torch.arange(10).repeat(2)
        reference = y.clone()
        reference[0] = 1
        reference[1] = -1
        candidate = y.clone()
        candidate[2] = -1
        result = analysis.error_comparison(y, candidate, reference)
        self.assertEqual((result["repaired"], result["broken"], result["net_correct"]), (2, 1, 1))
        self.assertEqual(result["delta_pp"], 5.0)
        self.assertEqual(sum(r["net_correct"] for r in result["classes"]), 1)
        self.assertEqual(len(result["classes"]), 10)
        self.assertTrue(all(r["support"] == 2 for r in result["classes"]))

    def test_tie_counts_as_wrong(self):
        X = torch.eye(2, dtype=torch.int64)
        W = torch.zeros(10, 2, dtype=torch.int32)
        W[0, 0] = W[1, 0] = 2
        W[1, 1] = 3
        predictions, metrics = analysis.prediction_metrics(X, torch.tensor([0, 1]), W)
        self.assertEqual(predictions.tolist(), [-1, 1])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["ties"], 1)
        self.assertEqual(metrics["confusion_true_rows_pred_cols_last_is_tie"][0][10], 1)

    def test_normalized_margin_scale_invariance(self):
        X = torch.eye(2, dtype=torch.int64)
        W = torch.zeros(10, 2, dtype=torch.int32)
        W[0, 0], W[1, 1] = 2, 3
        y = torch.tensor([0, 0])
        p1, m1 = analysis.prediction_metrics(X, y, W)
        p2, m2 = analysis.prediction_metrics(X, y, 7 * W)
        self.assertTrue(torch.equal(p1, p2))
        self.assertAlmostEqual(m1["normalized_margin_mean"], m2["normalized_margin_mean"])
        self.assertNotEqual(m1["raw_hinge"], m2["raw_hinge"])


if __name__ == "__main__":
    unittest.main()
