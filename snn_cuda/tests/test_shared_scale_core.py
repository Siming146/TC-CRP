import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import shared_scale_core as core

torch = core.torch
torch.set_num_threads(2)


class SharedScaleTest(unittest.TestCase):
    def test_exhaustive_small_zero_sum_rows(self):
        for values in itertools.product(range(-2, 3), repeat=3):
            u = torch.tensor([list(values) + [-sum(values)]], dtype=torch.int64)
            for k in (1, 2):
                for reference in (1, 11, 101):
                    q, denominator = core.calibrate_fixed_shared(u, reference, k, Q=7)
                    self.assertEqual(int(q.sum()), 0)
                    self.assertLessEqual(int(q.abs().max()), 7)
                    self.assertLessEqual(int(q.abs().sum()), 2 * k * 7)
                    self.assertLess(float((q.double()/7-k*u.double()/denominator).abs().max()), 1/7+1e-14)
                    self.assertGreaterEqual(int((u*q).sum()), 0)

    def test_weak_proportions_and_ties(self):
        u = torch.tensor([[1, 1, -1, -1]], dtype=torch.int64)
        q, _ = core.calibrate_fixed_shared(u, 200, k=1, Q=200)
        stronger, _ = core.calibrate_fixed_shared(3*u, 200, k=1, Q=200)
        self.assertTrue(torch.equal(3*q, stronger))
        tied = core.round_with_denominator(u, 2, k=1, Q=1)
        self.assertEqual(tied.tolist(), [[1, 0, -1, 0]])

    def test_clip_then_recover_not_running_max(self):
        u = torch.tensor([[1, -1]], dtype=torch.int64)
        _, d1 = core.calibrate_fixed_shared(100*u, 10, k=1)
        _, d2 = core.calibrate_fixed_shared(u, 10, k=1)
        self.assertEqual((d1, d2), (100, 10))

    def test_prefix_only_and_zero(self):
        prefix = torch.tensor([[[1, -1]], [[2, -2]]], dtype=torch.int64)
        reference = core.reference_from_prefix(prefix, k=1)
        self.assertEqual(reference, 2)
        core.calibrate_fixed_shared(100*prefix[0], reference, k=1)
        self.assertEqual(core.reference_from_prefix(prefix, k=1), reference)
        q, d = core.calibrate_fixed_shared(torch.zeros((2, 4), dtype=torch.int64), 1, k=1)
        self.assertFalse(q.any())
        self.assertEqual(d, 1)

    def test_invalid_and_overflow(self):
        for u in (torch.tensor([[1, 0]]), torch.tensor([[core.MAX_INT, -core.MAX_INT]])):
            with self.assertRaises((ValueError, OverflowError)):
                core.calibrate_fixed_shared(u, 1, k=1)
        with self.assertRaises(ValueError):
            core.calibrate_fixed_shared(torch.tensor([[1., -1.]]), 1, k=1)

    def test_continuous_pair_and_accumulation(self):
        u = torch.tensor([[2, -2, 100, -100], [1, -1, 0, 0], [-3, 3, -100, 100]])
        q, d = core.calibrate_fixed_shared(u, 1000, k=1)
        z = u.double()/d
        self.assertTrue(torch.allclose(z[0]-z[1], (u[0]-u[1]).double()/d))
        # Unclipped temporal sum keeps the original direction, up to rounding.
        seq = [100*u, -u, -u]
        reference = 100000
        pairs = [core.calibrate_fixed_shared(v, reference, k=1) for v in seq]
        self.assertTrue(all(d == reference for _, d in pairs))
        rounded_sum = sum(q.double()/core.Q_FIXED for q, _ in pairs)
        target = sum(v.double()/reference for v in seq)
        self.assertLess(float((rounded_sum-target).abs().max()), len(seq)/core.Q_FIXED)


if __name__ == "__main__":
    unittest.main()
