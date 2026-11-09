"""CPU checks for the corrected pending-state counterfactual (v2); no training."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyze_pending_counterfactual_v2 as v2

torch = v2.torch
torch.set_num_threads(2)

Q_SPEC = 8
DIM = 6
K = 2


def engine(pending, rows=3):
    return {"k": K, "bound": 10 ** 9,
            "W": torch.zeros(rows, DIM, dtype=torch.int32),
            "memory": torch.zeros(rows, DIM, dtype=torch.int64),
            "pending": pending}


def pend(active, row_cursor, pair_cursor, pairs=None, q=None):
    return {"active": active, "row_cursor": row_cursor, "pair_cursor": pair_cursor,
            "pairs": pairs, "q": q if q is not None else torch.zeros(3, DIM, dtype=torch.int64)}


class PendingPlanTest(unittest.TestCase):
    def test_partial_row_is_excluded_entirely(self):
        q = torch.zeros(3, DIM, dtype=torch.int64)
        q[0, :3] = torch.tensor([5, -3, -2])
        q[1, :3] = torch.tensor([4, -4, 0])
        frozen = (torch.tensor([0, 1]), torch.tensor([5, 4]))
        state = engine(pend([0, 1], row_cursor=0, pair_cursor=1, pairs=frozen, q=q))
        rows = v2.pending_plan(state, K, Q_SPEC)
        # row 0 is mid-row and excluded; only row 1 remains
        self.assertEqual([r["class_id"] for r in rows], [1])
        self.assertTrue(rows[0]["excluded_partial_row"])

    def test_row_boundary_keeps_the_current_row(self):
        q = torch.zeros(3, DIM, dtype=torch.int64)
        q[0, :3] = torch.tensor([5, -3, -2])
        q[1, :3] = torch.tensor([4, -4, 0])
        q[2, :3] = torch.tensor([3, 0, -3])
        state = engine(pend([0, 1, 2], row_cursor=1, pair_cursor=0, pairs=None, q=q))
        rows = v2.pending_plan(state, K, Q_SPEC)
        self.assertEqual([r["class_id"] for r in rows], [1, 2])
        self.assertFalse(any(r["excluded_partial_row"] for r in rows))

    def test_deltas_are_zero_sum_and_partition_the_quota(self):
        q = torch.zeros(3, DIM, dtype=torch.int64)
        q[1, :4] = torch.tensor([20, 5, 0, -25])
        state = engine(pend([1], row_cursor=0, pair_cursor=0, pairs=None, q=q))
        rows = v2.pending_plan(state, K, Q_SPEC)
        ada = v2.delta_from_pairs(rows, 3, DIM, "ada_remaining")
        full = v2.delta_from_pairs(rows, 3, DIM, "full_remaining")
        drop = full - ada
        for delta in (ada, full, drop):
            self.assertFalse(bool(delta.sum(1).any()))
        self.assertEqual(int((ada != 0).sum()) + int((drop != 0).sum()), 2 * K * len(rows))
        self.assertEqual(int((full != 0).sum()), 2 * K * len(rows))
        self.assertFalse(bool(((ada != 0) & (drop != 0)).any()))

    def test_gap_rule_keeps_the_aligned_prefix(self):
        # tails are 20 and 5 against the zero tail; only 20 exceeds Q_SPEC = 8
        m = torch.tensor([20, 5, 0, 0, 0, 0], dtype=torch.int64)
        plus, minus, gaps, kept = v2.tails_and_gaps(m, K, Q_SPEC)
        self.assertEqual(gaps.tolist(), [20, 5])
        self.assertEqual(kept, 1)
        m2 = torch.tensor([3, -1, 0, 0, 0, 0], dtype=torch.int64)
        _, _, gaps2, kept2 = v2.tails_and_gaps(m2, K, Q_SPEC)
        self.assertEqual(kept2, 0)
        self.assertTrue(bool((gaps2 <= Q_SPEC).all()))


class TransitionTest(unittest.TestCase):
    def test_fixed_rival_margin_and_error_classification(self):
        before = torch.tensor([[5.0, 3.0, 1.0], [1.0, 5.0, 4.0]], dtype=torch.float64)
        after = torch.tensor([[4.0, 3.0, 2.0], [1.0, 4.0, 5.0]], dtype=torch.float64)
        y = torch.tensor([0, 1])
        step = v2.transitions(before, after, y)
        # sample 0: fixed rival stays class 1, margin 2 -> 1
        self.assertEqual(step["delta_fixed_rival"][0].item(), -1.0)
        self.assertEqual(step["delta_margin"][0].item(), -1.0)
        # sample 1: rival at class 2 both sides, true-class margin 1 -> -1
        self.assertEqual(step["delta_fixed_rival"][1].item(), -2.0)
        self.assertEqual(step["delta_margin"][1].item(), -2.0)
        self.assertEqual(step["introduced_errors"], 1)
        self.assertEqual(step["corrected_errors"], 0)
        self.assertEqual(step["prediction_flips"], 1)

    def test_fixed_rival_does_not_jump_when_the_rival_switches(self):
        before = torch.tensor([[5.0, 4.0, 1.0]], dtype=torch.float64)
        after = torch.tensor([[5.0, 1.0, 4.5]], dtype=torch.float64)
        y = torch.tensor([0])
        step = v2.transitions(before, after, y)
        self.assertEqual(step["rival_switched"], 1)
        # margin follows the new strongest rival; fixed-rival keeps class 1
        self.assertAlmostEqual(step["delta_margin"][0].item(), (5.0 - 4.5) - (5.0 - 4.0), places=6)
        self.assertAlmostEqual(step["delta_fixed_rival"][0].item(), (5.0 - 1.0) - (5.0 - 4.0), places=6)

    def test_ties_count_as_wrong_for_prediction_but_not_for_margins(self):
        before = torch.tensor([[3.0, 3.0], [5.0, 1.0]], dtype=torch.float64)
        after = torch.tensor([[4.0, 3.0], [5.0, 1.0]], dtype=torch.float64)
        y = torch.tensor([0, 0])
        step = v2.transitions(before, after, y)
        self.assertEqual(step["tie_involved"], 1)
        # a tie-involved transition is reported separately, not as a correction
        self.assertEqual(step["corrected_errors"], 0)
        self.assertEqual(step["prediction_flips"], 1)


if __name__ == "__main__":
    unittest.main()
