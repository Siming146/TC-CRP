"""Exhaustive CPU checks for the isolated adaptive-quota operator; no training."""
import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # for snn_cuda.*
import adaptive_quota_core as core

torch = core.torch
torch.set_num_threads(2)

Q_SPEC = 8          # small denominator keeps the exhaustive grid readable
BOUND = 10 ** 9


def feasible_actions(d, k):
    """Enumerate A_{<=k} = {delta in {-1,0,1}^d : sum=0, ||delta||_0 <= 2k}."""
    out = []
    for delta in itertools.product((-1, 0, 1), repeat=d):
        if sum(delta) != 0 or sum(x != 0 for x in delta) > 2 * k:
            continue
        out.append(torch.tensor(delta, dtype=torch.int64))
    return out


def action_of(plus, minus, d):
    delta = torch.zeros(d, dtype=torch.int64)
    delta[plus] = 1
    delta[minus] = -1
    return delta


class OptimalityTest(unittest.TestCase):
    def test_adaptive_action_minimises_squared_residual_over_at_most_k(self):
        cases = ((4, 1, range(-20, 21, 4)), (4, 2, range(-20, 21, 4)),
                 (5, 2, range(-16, 17, 8)))
        for d, k, grid in cases:
            actions = feasible_actions(d, k)
            assert len(actions) > 0
            matrix = torch.stack(actions)
            checked = 0
            for values in itertools.product(grid, repeat=d):
                m = torch.tensor(values, dtype=torch.int64)
                plus, minus = core.adaptive_pairs(m, torch.zeros(d, dtype=torch.int64),
                                                  BOUND, k, Q_SPEC)
                delta = action_of(plus, minus, d)
                self.assertEqual(int(delta.sum()), 0)
                self.assertLessEqual(int((delta != 0).sum()), 2 * k)
                residual = ((m[None, :] - Q_SPEC * matrix) ** 2).sum(1)
                chosen = int(((m - Q_SPEC * delta) ** 2).sum())
                self.assertEqual(chosen, int(residual.min()))
                checked += 1
            self.assertGreater(checked, 100)

    def test_action_never_increases_the_residual(self):
        for values in itertools.product(range(-24, 25, 6), repeat=4):
            m = torch.tensor(values, dtype=torch.int64)
            plus, minus = core.adaptive_pairs(m, torch.zeros(4, dtype=torch.int64),
                                              BOUND, 2, Q_SPEC)
            delta = action_of(plus, minus, 4)
            self.assertLessEqual(int(((m - Q_SPEC * delta) ** 2).sum()),
                                 int((m ** 2).sum()))

    def test_gap_identity_holds_for_the_kept_pairs(self):
        m = torch.tensor([30, 21, 9, 4, -8, -17, -31], dtype=torch.int64)
        plus, minus = core.adaptive_pairs(m, torch.zeros(7, dtype=torch.int64),
                                          BOUND, 2, Q_SPEC)
        j = int(plus.numel())
        gaps = core.pair_gaps(m, 2)[:j]
        self.assertTrue(bool((gaps > Q_SPEC).all()))
        delta = action_of(plus, minus, 7)
        observed = int((m ** 2).sum()) - int(((m - Q_SPEC * delta) ** 2).sum())
        self.assertEqual(int((2 * Q_SPEC * (gaps - Q_SPEC)).sum()), observed)


class BehaviourTest(unittest.TestCase):
    def test_gaps_are_non_increasing_so_kept_pairs_are_a_prefix(self):
        generator = torch.Generator().manual_seed(20260920)
        for _ in range(20):
            m = torch.randint(-1000, 1001, (16,), generator=generator, dtype=torch.int64)
            gaps = core.pair_gaps(m, 5)
            self.assertTrue(bool((gaps[:-1] >= gaps[1:]).all()))
            kept = core.kept_pairs(m, 5, Q_SPEC)
            plus, minus = core.adaptive_pairs(m, torch.zeros(16, dtype=torch.int64),
                                              BOUND, 5, Q_SPEC)
            self.assertEqual(int(plus.numel()), kept)
            order = torch.argsort(m, descending=True, stable=True)
            self.assertTrue(torch.equal(plus, order[:kept]))

    def test_small_demand_spends_nothing(self):
        m = torch.tensor([3, -1, 0, 0, 0, 0, -2], dtype=torch.int64)
        plus, minus = core.adaptive_pairs(m, torch.zeros(7, dtype=torch.int64),
                                          BOUND, 3, Q_SPEC)
        self.assertEqual(plus.numel(), 0)
        self.assertEqual(minus.numel(), 0)

    def test_full_quota_reproduces_the_incumbent_update(self):
        from snn_cuda.pairing import apply_pairs, topk_pairs
        m = torch.tensor([5 * Q_SPEC, 4 * Q_SPEC, 0, 0, 0, 0, -4 * Q_SPEC, -5 * Q_SPEC],
                         dtype=torch.int64)
        w = torch.zeros(8, dtype=torch.int32)
        plus, minus = core.adaptive_pairs(m, w, BOUND, 2, Q_SPEC)
        ref_plus, ref_minus = topk_pairs(m, w, BOUND, 2)
        self.assertEqual(int(plus.numel()), 2)
        # identical +1 and -1 sets; the index order differs (aligned vs crossed)
        self.assertTrue(torch.equal(torch.sort(plus).values, torch.sort(ref_plus).values))
        self.assertTrue(torch.equal(torch.sort(minus).values, torch.sort(ref_minus).values))
        w_ada, w_ref = w.clone(), w.clone()
        apply_pairs(w_ada, plus, minus, BOUND)
        apply_pairs(w_ref, ref_plus, ref_minus, BOUND)
        self.assertTrue(torch.equal(w_ada, w_ref))

    def test_partial_demand_keeps_only_the_leading_prefix(self):
        # aligned gaps: 36 (kept), 6 (dropped), 0 (dropped) with Q_SPEC = 8
        m = torch.tensor([20, 5, 0, 0, 0, 0, -1, -16], dtype=torch.int64)
        gaps = core.pair_gaps(m, 3)
        self.assertEqual(gaps.tolist(), [36, 6, 0])
        plus, minus = core.adaptive_pairs(m, torch.zeros(8, dtype=torch.int64),
                                          BOUND, 3, Q_SPEC)
        self.assertEqual(int(plus.numel()), 1)

    def test_bound_dropped_pairs_are_not_replaced(self):
        m = torch.tensor([10 * Q_SPEC, 9 * Q_SPEC, -9 * Q_SPEC, -10 * Q_SPEC],
                         dtype=torch.int64)
        w = torch.tensor([1, 1, -1, -1], dtype=torch.int32)   # all endpoints saturated
        plus, minus = core.adaptive_pairs(m, w, 1, 2, Q_SPEC)
        self.assertEqual(plus.numel(), 0)
        self.assertEqual(minus.numel(), 0)

    def test_invalid_k_is_rejected(self):
        m = torch.zeros(6, dtype=torch.int64)
        for k in (0, 4):
            with self.assertRaises(ValueError):
                core.adaptive_pairs(m, torch.zeros(6, dtype=torch.int32), BOUND, k, Q_SPEC)


if __name__ == "__main__":
    unittest.main()
