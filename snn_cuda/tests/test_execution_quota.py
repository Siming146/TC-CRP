"""CPU algebra checks for the fixed-quota execution check; no training."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import analyze_execution_quota as quota

torch = quota.torch
torch.set_num_threads(2)

Q = quota.Q


def row(*values):
    """One zero-sum class row; the trailing coordinate closes the sum."""
    values = list(values)
    values.append(-sum(values))
    return torch.tensor(values, dtype=torch.int64)


def stream(*rows):
    """One batch per row, one class per batch: shape (T, C, d)."""
    return torch.stack([r.unsqueeze(0) for r in rows])


class PairedGapsTest(unittest.TestCase):
    def test_gap_criterion_matches_exact_residual_change(self):
        m = torch.tensor([10, 6, 1, -2, -5, -9], dtype=torch.int64)
        k = 2
        gaps = quota.paired_gaps(m, k)
        # i-th largest paired with the i-th smallest
        self.assertEqual(gaps.tolist(), [10 - (-9), 6 - (-5)])
        order = torch.argsort(m, descending=True, stable=True)
        delta = torch.zeros_like(m)
        delta[order[:k]] = 1
        delta[order[-k:]] = -1
        self.assertEqual(int(delta.sum()), 0)
        observed = quota.l2_sq(m) - quota.l2_sq(m - Q * delta)
        predicted = int((2 * Q * (gaps - Q)).sum().item())
        self.assertEqual(predicted, observed)

    def test_gap_sign_classifies_beneficial_neutral_harmful(self):
        gaps = torch.tensor([2 * Q, Q + 1, Q, Q - 1, 0], dtype=torch.int64)
        self.assertEqual(int((gaps > Q).sum()), 2)
        self.assertEqual(int((gaps == Q).sum()), 1)
        self.assertEqual(int((gaps < Q).sum()), 2)


class SimulationTest(unittest.TestCase):
    def test_small_demand_makes_every_fixed_pair_harmful(self):
        result = quota.simulate(stream(row(1, -1, 0, 0)), k=2, q_scale=Q,
                                bound=quota.BOUND)
        totals = result["totals"]
        self.assertEqual(totals["pairs_applied"], 2)
        self.assertEqual(totals["pairs_harmful"], 2)
        self.assertEqual(totals["pairs_beneficial"], 0)
        self.assertEqual(totals["stop_pairs"], 0)
        # forced unit moves increase the residual: no progress per action
        step = result["steps"][0]["rows"][0]
        self.assertLess(step["residual_l2_sq_before_action"],
                        step["residual_l2_sq_after_action"])
        self.assertTrue(totals["gap_exact_ok"])
        self.assertTrue(totals["stop_not_worse"])

    def test_large_demand_yields_beneficial_and_neutral_pairs(self):
        result = quota.simulate(stream(row(8, 4, -4, -8, 0, 0, 0, 0)), k=2,
                                q_scale=8, bound=quota.BOUND)
        totals = result["totals"]
        self.assertEqual((totals["pairs_beneficial"], totals["pairs_neutral"],
                          totals["pairs_harmful"]), (1, 1, 0))
        self.assertEqual(totals["stop_pairs"], 1)
        self.assertEqual(totals["pairs_applied"], 2)

    def test_j_matches_pair_count_and_rows_are_zero_sum(self):
        result = quota.simulate(stream(row(5, -3, -2, 0), row(-4, 4, 0, 0)), k=1,
                                q_scale=8, bound=quota.BOUND)
        rows = [r for step in result["steps"] for r in step["rows"]]
        self.assertEqual(sum(r["pairs_ok"] for r in rows), result["totals"]["pairs_applied"])
        self.assertEqual(sum(r["J"] for r in rows), 2 * result["totals"]["pairs_applied"])
        for step in result["steps"]:
            self.assertEqual(sum(r["pairs_ok"] for r in step["rows"]), step["batch_J"] // 2)

    def test_reversal_is_counted_when_a_coordinate_is_moved_back(self):
        result = quota.simulate(stream(row(Q, 0, 0), row(-Q, 0, 0)), k=1,
                                q_scale=Q, bound=quota.BOUND)
        # step 0: +1 on the largest, -1 on the smallest; step 1 flips both
        self.assertEqual(result["totals"]["reversal_actions"], 2)
        self.assertEqual(result["totals"]["unit_actions"], 4)

    def test_pairs_are_dropped_once_the_weight_bound_binds(self):
        result = quota.simulate(stream(row(Q, 0, 0), row(Q, 0, 0)), k=1,
                                q_scale=Q, bound=1)
        self.assertEqual(result["totals"]["pairs_applied"], 1)
        self.assertEqual(result["totals"]["pairs_dropped_by_bound"], 1)
        self.assertFalse(all(r["matched_proposal"] for step in result["steps"]
                             for r in step["rows"]))

    def test_random_streams_keep_the_identity_and_the_stop_reference(self):
        generator = torch.Generator().manual_seed(20260920)
        for _ in range(6):
            raw = torch.randint(-40, 41, (4, 3, 16), generator=generator,
                                dtype=torch.int64)
            raw[..., 0] -= raw.sum(-1)                     # enforce exact zero sum
            self.assertFalse(bool(raw.sum(-1).any()))
            result = quota.simulate(raw, k=3, q_scale=Q, bound=quota.BOUND)
            self.assertTrue(result["totals"]["gap_exact_ok"])
            self.assertTrue(result["totals"]["stop_not_worse"])
            self.assertTrue(result["totals"]["demand_domain_ok"])
            self.assertEqual(result["totals"]["pairs_dropped_by_bound"], 0)


if __name__ == "__main__":
    unittest.main()
