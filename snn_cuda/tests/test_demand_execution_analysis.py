"""Small CPU-only tests for the fixed-checkpoint diagnostic."""
import importlib.util
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "demand_analysis", Path(__file__).resolve().parents[1] / "tools/analyze_demand_execution.py")
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)
torch = analysis.torch


class DemandExecutionTest(unittest.TestCase):
    def test_four_outcomes_and_ties(self):
        y = torch.zeros(4, dtype=torch.long)
        s = torch.zeros((4, 10), dtype=torch.float64)
        w = s.clone()
        s[:, 0] = torch.tensor([2., 2., 0., 0.])
        w[:, 0] = torch.tensor([2., 0., 2., 0.])
        summary, samples = analysis.summarize(y, s, w)
        self.assertEqual(list(summary["counts"].values()), [1, 1, 1, 1])
        self.assertEqual(summary["S_ties"], 2)
        self.assertEqual(summary["W_ties"], 2)
        self.assertEqual(summary["S_minus_W_pp"], 0)
        self.assertEqual(summary["certified_preserved_correct"], 1)
        self.assertEqual(summary["classes"][6]["S_accuracy"], None)
        self.assertEqual(samples["pred_W"].tolist(), [0, -1, 0, -1])

    def test_rival_switch_is_not_same_rival_error(self):
        y = torch.tensor([0])
        s = torch.tensor([[5., 4., 0.]], dtype=torch.float64)
        w = torch.tensor([[5., 0., 6.]], dtype=torch.float64)
        summary, samples = analysis.summarize(y, s, w)
        self.assertEqual(summary["counts"]["lost_S_correct_W_wrong"], 1)
        self.assertEqual(samples["margin_S"].item(), 1.)
        self.assertEqual(samples["margin_W"].item(), -1.)
        self.assertEqual(samples["max_abs_pair_projection_error"].item(), 6.)
        error_scores = s - w
        ms = s[:, :1] - s
        mw = w[:, :1] - w
        self.assertTrue(torch.equal(ms - (error_scores[:, :1] - error_scores), mw))


if __name__ == "__main__":
    unittest.main()
