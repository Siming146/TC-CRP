"""CPU checks for the v2.1 control-replay pair lists; no training, no GPU."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import control_replay_core as core

torch = core.torch
torch.set_num_threads(2)

D = core.D_DIM
K = core.K_PAIRS
Q = core.Q_FIXED


def ramp_m(d=D):
    """Strictly decreasing residual: order is the identity, so pair lists are checkable."""
    return torch.arange(d, 0, -1, dtype=torch.int64) * (Q // 4)


class PairListTest(unittest.TestCase):
    def test_c0_is_aligned_and_valid(self):
        m = ramp_m()
        _, order = core.j_star(m)
        for c in (1, 7, K):
            pairs = core.pairs_c0(order, c)
            self.assertTrue(core.validate_pairs(pairs, c))
            self.assertEqual(pairs[0], (int(order[0]), int(order[D - 1])))
            self.assertEqual(pairs[-1], (int(order[c - 1]), int(order[D - c])))

    def test_c2_at_full_quota_reproduces_the_incumbent_list(self):
        from snn_cuda.pairing import topk_pairs
        m = ramp_m()
        _, order = core.j_star(m)
        pairs = core.pairs_c2(order, K)
        plus, minus = topk_pairs(m, torch.zeros(D, dtype=torch.int32), 10 ** 9, K)
        reference = [(int(p), int(n)) for p, n in zip(plus.tolist(), minus.tolist())]
        self.assertEqual(core.pair_list_digest(pairs), core.pair_list_digest(reference))

    def test_c3_at_full_quota_equals_c0(self):
        m = ramp_m()
        _, order = core.j_star(m)
        self.assertEqual(core.pair_list_digest(core.pairs_c3(order, K)),
                         core.pair_list_digest(core.pairs_c0(order, K)))

    def test_c3_is_the_lowest_ranked_slice_of_the_aligned_budget(self):
        m = ramp_m()
        _, order = core.j_star(m)
        full = core.pairs_c0(order, K)
        tail = core.pairs_c3(order, 5)
        self.assertEqual(core.pair_list_digest(tail), core.pair_list_digest(full[K - 5:]))

    def test_c1_follows_the_current_batch_demand_not_the_residual(self):
        m = ramp_m()                              # m strictly decreasing -> C0 pair = (0, D-1)
        steps = torch.arange(1, D + 1, dtype=torch.int64)
        q_row = steps * Q                          # q strictly increasing -> C1 pair = (D-1, 0)
        pairs = core.pairs_c1(q_row, 1)
        self.assertEqual(pairs, [(D - 1, 0)])
        _, order_m = core.j_star(m)
        self.assertEqual(core.pairs_c0(order_m, 1), [(0, D - 1)])
        for c in (1, 5, K):
            self.assertTrue(core.validate_pairs(core.pairs_c1(q_row, c), c))

    def test_all_rules_produce_the_same_pair_count_and_zero_sum(self):
        m = ramp_m()
        j, order = core.j_star(m)
        for c in (j, K):
            for rule in ("C0", "C2", "C3"):
                pairs = getattr(core, f"pairs_{rule.lower()}")(order, c)
                self.assertEqual(len(pairs), c)
                self.assertEqual(int(core.row_delta(pairs).sum()), 0)
            for rep in range(2):
                pairs = core.pairs_random(c, core.random_seed(3, c, rep))
                self.assertEqual(len(pairs), c)
                self.assertEqual(int(core.row_delta(pairs).sum()), 0)

    def test_invalid_lists_are_rejected(self):
        with self.assertRaises(AssertionError):
            core.validate_pairs([(0, 1), (2, 1)], 2)      # coordinate reused across sides
        with self.assertRaises(AssertionError):
            core.validate_pairs([(0, 1), (0, 2)], 2)      # repeated on one side
        with self.assertRaises(AssertionError):
            core.validate_pairs([(0, D)], 1)              # out of range


class RandomControlTest(unittest.TestCase):
    def test_seed_is_reproducible_and_repetitions_differ(self):
        first = core.pairs_random(16, core.random_seed(5, 16, 0))
        again = core.pairs_random(16, core.random_seed(5, 16, 0))
        other = core.pairs_random(16, core.random_seed(5, 16, 1))
        self.assertEqual(core.pair_list_digest(first), core.pair_list_digest(again))
        self.assertNotEqual(core.pair_list_digest(first), core.pair_list_digest(other))

    def test_seed_does_not_depend_on_traversal_order(self):
        self.assertEqual(core.random_seed(7, 11, 3), core.random_seed(7, 11, 3))
        self.assertNotEqual(core.random_seed(7, 11, 3), core.random_seed(8, 11, 3))
        self.assertNotEqual(core.random_seed(7, 11, 3), core.random_seed(7, 12, 3))

    def test_repetitions_cover_eight_draws(self):
        self.assertEqual(core.N_REPEATS, 8)
        digests = {core.pair_list_digest(core.pairs_random(9, core.random_seed(2, 9, r)))
                   for r in range(core.N_REPEATS)}
        self.assertEqual(len(digests), core.N_REPEATS)


class MechanicalQuantityTest(unittest.TestCase):
    def test_tracking_gain_closed_form_matches_the_definition(self):
        m = ramp_m()
        _, order = core.j_star(m)
        for pairs in (core.pairs_c0(order, 12), core.pairs_c2(order, 12),
                      core.pairs_c3(order, 12), core.pairs_random(12, core.random_seed(1, 12, 0))):
            gaps = core.pair_gaps(m, pairs)
            self.assertEqual(core.tracking_gain(gaps), core.tracking_gain_direct(m, pairs))

    def test_gain_sign_follows_the_gap_rule(self):
        m = ramp_m()
        _, order = core.j_star(m)
        big = core.pair_gaps(m, core.pairs_c0(order, 4))
        self.assertTrue(bool((big > Q).all()))
        self.assertGreater(core.tracking_gain(big), 0)
        tight = torch.tensor([Q - 1, Q - 5], dtype=torch.int64)
        self.assertLess(core.tracking_gain(tight), 0)

    def test_projections_are_signed_sums(self):
        m = ramp_m()
        _, order = core.j_star(m)
        pairs = core.pairs_c0(order, 5)
        z = m.double() / Q
        self.assertAlmostEqual(core.demand_projection(z, pairs),
                               float(sum(z[p] - z[n] for p, n in pairs)), places=6)
        self.assertEqual(core.direction_correct(z, pairs), 5)

    def test_j_star_is_a_prefix_of_a_nonincreasing_gap_sequence(self):
        generator = torch.Generator().manual_seed(20260920)
        for _ in range(10):
            m = torch.randint(-5 * Q, 5 * Q, (D,), generator=generator, dtype=torch.int64)
            j, order = core.j_star(m)
            gaps = m[order[:K]] - m[torch.flip(order, dims=[0])[:K]]
            self.assertTrue(bool((gaps[:-1] >= gaps[1:]).all()))
            self.assertEqual(j, int((gaps > Q).sum()))
            self.assertTrue(0 <= j <= K)



if __name__ == "__main__":
    unittest.main()
