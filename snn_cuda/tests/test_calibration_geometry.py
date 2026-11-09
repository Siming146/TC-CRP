"""CPU algebra checks for calibration diagnosis; no training."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import analyze_calibration_geometry as analysis

torch = analysis.torch


class CalibrationGeometryTest(unittest.TestCase):
    def test_scale_invariance_and_capacity(self):
        u = torch.tensor([[2, -2, 100, -100], [1, -1, 0, 0], [-3, 3, -100, 100]])
        _, z, q, _ = analysis.geometry(u, 1)
        _, za, qa, _ = analysis.geometry(7 * u, 1)
        self.assertTrue(torch.equal(q, qa))
        self.assertTrue(torch.allclose(z, za))
        self.assertTrue(((u.double() * q).sum(1) > 0).all())

    def test_pair_reversal_without_losing_aggregate_alignment(self):
        u = torch.tensor([[2, -2, 100, -100], [1, -1, 0, 0], [-3, 3, -100, 100]])
        _, z, q, shared = analysis.geometry(u, 1)
        x, y = torch.tensor([[1, 0, 0, 0]]), torch.tensor([0])
        self.assertGreater(float((u[0] - u[1]) @ x[0]), 0)
        self.assertLess(float((z[0] - z[1]) @ x[0].double()), 0)
        self.assertGreater(float((shared[0] - shared[1]) @ x[0].double()), 0)
        r = analysis.pair_geometry(x, y, u, z, q)
        self.assertGreater(r["positive_to_negative_after_row_scaling"], 0)

    def test_temporal_equalization_and_zero_row(self):
        u = torch.tensor([[1, -1, 0, 0], [-1, 1, 0, 0], [0, 0, 0, 0]])
        _, _, first, _ = analysis.geometry(100 * u, 1)
        _, _, second, _ = analysis.geometry(-u, 1)
        self.assertFalse((first + second).any())
        self.assertTrue((100 * u - u).any())
        self.assertLess(float(((100 * u - 2 * u).double() * (first + 2 * second)).sum()), 0)
        self.assertFalse(first[2].any())


if __name__ == "__main__":
    unittest.main()
