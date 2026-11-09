"""CPU algebra checks for the dropped-pair impact metric; no training."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyze_dropped_impact as impact

torch = impact.torch
torch.set_num_threads(2)

Q_SPEC = 8


class PairDeltaTest(unittest.TestCase):
    def test_kept_and_dropped_partition_all_k_pairs(self):
        m = torch.tensor([20, 5, 0, 0, 0, 0, -1, -16], dtype=torch.int64)
        keep, drop, kept = impact.pair_deltas(m, 3, Q_SPEC)
        self.assertEqual(kept, 1)
        self.assertEqual(int(keep.sum()), 0)
        self.assertEqual(int(drop.sum()), 0)
        self.assertEqual(int((keep != 0).sum()), 2 * kept)
        self.assertEqual(int((drop != 0).sum()), 2 * (3 - kept))
        # every coordinate is touched at most once in total
        self.assertFalse(bool(((keep != 0) & (drop != 0)).any()))

    def test_full_quota_keeps_everything_and_drops_nothing(self):
        m = torch.tensor([5 * Q_SPEC, 4 * Q_SPEC, 0, 0, 0, 0, -4 * Q_SPEC, -5 * Q_SPEC],
                         dtype=torch.int64)
        keep, drop, kept = impact.pair_deltas(m, 2, Q_SPEC)
        self.assertEqual(kept, 2)
        self.assertEqual(int((keep != 0).sum()), 4)
        self.assertEqual(int(drop.abs().sum()), 0)

    def test_weak_demand_drops_the_whole_quota(self):
        m = torch.tensor([3, -1, 0, 0, 0, 0, -2], dtype=torch.int64)
        keep, drop, kept = impact.pair_deltas(m, 3, Q_SPEC)
        self.assertEqual(kept, 0)
        self.assertEqual(int(keep.abs().sum()), 0)
        self.assertEqual(int((drop != 0).sum()), 6)


class ScoringTest(unittest.TestCase):
    def test_margin_and_ties(self):
        scores = torch.tensor([[1.0, 3.0, 3.0], [5.0, 1.0, 2.0]], dtype=torch.float64)
        y = torch.tensor([0, 0])
        prediction, margin = impact.margin_and_prediction(scores, y)
        self.assertEqual(prediction[0].item(), -1)          # tie counts as wrong
        self.assertEqual(prediction[1].item(), 0)
        self.assertEqual(margin[1].item(), 5.0 - 2.0)

    def test_removed_part_only_shifts_scores_through_its_own_delta(self):
        X = torch.tensor([[1.0, 0.0, -2.0], [0.0, 3.0, 1.0]], dtype=torch.float64)
        W = torch.zeros(2, 3, dtype=torch.int64)
        delta_kept = torch.tensor([[1, -1, 0], [0, 0, 0]], dtype=torch.int64)
        delta_dropped = torch.tensor([[0, 0, 0], [0, 1, -1]], dtype=torch.int64)
        kept_scores = X @ (W + delta_kept).double().t()
        full_scores = X @ (W + delta_kept + delta_dropped).double().t()
        self.assertTrue(torch.allclose(full_scores - kept_scores,
                                       X @ delta_dropped.double().t()))


if __name__ == "__main__":
    unittest.main()
