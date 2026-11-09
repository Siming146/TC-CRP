"""Small synthetic CPU checks; no real training data or CUDA."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from snn_cuda.budget_tracking import apply_S
from snn_cuda.budget_tracking_pilot import (
    METHODS, begin_batch, commit, diagnostics, initial_state,
)
from snn_cuda.experiments.run_publication_v22 import apply_H2


def drain(state, quota=3):
    while state["pending"] is not None:
        commit(state, quota)


class PairCheckpointTests(unittest.TestCase):
    def test_reference_and_real_serialization_resume(self):
        generator = torch.Generator().manual_seed(71)
        for method in METHODS:
            state = initial_state(method, rows=3, dim=12, k=4)
            W = state["W"].clone()
            memory = state["memory"].clone()
            for _ in range(3):
                V = torch.randint(-7, 8, (3, 12), generator=generator)
                begin_batch(state, V)
                # Cut inside a row, not merely between rows/batches.
                commit(state, 1)
                with tempfile.TemporaryDirectory(prefix="bt3-check-") as directory:
                    saved = Path(directory) / "checkpoint.pt"
                    torch.save(state, saved)
                    restored = torch.load(saved, map_location="cpu", weights_only=False)
                drain(state, 128)
                drain(restored, 1)
                if method == "H2":
                    apply_H2(W, memory, V, 4, 10**9)
                else:
                    apply_S(method, W, memory, V, 4, 10**9)
                for actual in (state, restored):
                    self.assertTrue(torch.equal(W, actual["W"]))
                    self.assertTrue(torch.equal(memory, actual["memory"]))
                    self.assertEqual(diagnostics(actual)["identity_max_error"], 0)
                self.assertEqual(state["J"], restored["J"])

    def test_zero_constant_and_saturation(self):
        for method in METHODS:
            for V in (torch.zeros(2, 8, dtype=torch.int64),
                      torch.ones(2, 8, dtype=torch.int64),
                      torch.tensor([[8, 7, 6, 5, -5, -6, -7, -8]] * 2)):
                state = initial_state(method, rows=2, dim=8, k=3, bound=1)
                for _ in range(3):
                    W, M = state["W"].clone(), state["memory"].clone()
                    before = W.clone()
                    begin_batch(state, V)
                    start = state["J"]
                    drain(state, 1)
                    if method == "H2":
                        apply_H2(W, M, V, 3, 1)
                    else:
                        apply_S(method, W, M, V, 3, 1)
                    self.assertTrue(torch.equal(state["W"], W))
                    self.assertTrue(torch.equal(state["memory"], M))
                    self.assertEqual(state["J"] - start, int((W - before).abs().sum()))

    def test_checkpoint_budget_and_rng(self):
        state = initial_state("S-H2", rows=2, dim=12, k=4)
        V = torch.arange(24).reshape(2, 12)
        begin_batch(state, V)
        rng_before = torch.get_rng_state().clone()
        for target in (2, 6, 10, 16):
            while state["J"] < target:
                commit(state, min(3, (target - state["J"]) // 2))
            self.assertEqual(state["J"], target)
            diagnostics(state)
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        self.assertIsNone(state["pending"])

    def test_duplicate_batch_is_rejected(self):
        state = initial_state("H2", rows=2, dim=8, k=2)
        V = torch.ones(2, 8, dtype=torch.int64)
        begin_batch(state, V)
        with self.assertRaises(RuntimeError):
            begin_batch(state, V)

    def test_runner_resume_before_budget_evaluation(self):
        # Synthetic CPU-only harness for the real orchestration/resume path.
        # No cached images, GPU allocation, or task accuracy experiment.
        from snn_cuda.experiments import run_budget_tracking_pilot as runner
        X = (torch.arange(16 * 784).reshape(16, 784) % 31).int()
        y = torch.arange(16) % 10
        ids = torch.arange(16)

        def data(*_):
            return X, y, X[:4], y[:4], ids, ids[:4], {"synthetic": True}

        with tempfile.TemporaryDirectory(prefix="bt3-runner-check-") as directory:
            root = Path(directory)
            with patch.object(runner, "OUT", root), patch.object(runner, "load_data", data), \
                    patch.object(torch.Tensor, "cuda", lambda self: self), \
                    patch.object(torch.cuda, "reset_peak_memory_stats"), \
                    patch.object(torch.cuda, "max_memory_allocated", return_value=0):
                status = runner.one_run(torch, "H2", "synthetic", 2026, "test", time.time() + 60)
                self.assertEqual(status, "complete")
                dest = root / "pilot/H2/synthetic/seed_2026"
                final = torch.load(dest / "resume.pt", weights_only=False)
                first = torch.load(dest / "budget_1920.pt", weights_only=False)["state"]
                first["metrics"] = []
                first["val_calls"] = first["probe_calls"] = 0
                torch.save(first, dest / "resume.pt")
                status = runner.one_run(torch, "H2", "synthetic", 2026, "test", time.time() + 60)
                restored = torch.load(dest / "resume.pt", weights_only=False)
                self.assertEqual(status, "complete")
                self.assertTrue(torch.equal(final["engine"]["W"], restored["engine"]["W"]))
                self.assertTrue(torch.equal(final["engine"]["memory"], restored["engine"]["memory"]))
                self.assertEqual([m["budget"] for m in restored["metrics"]], [1920, 3840, 7680])
                self.assertEqual(restored["val_calls"], 3)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
