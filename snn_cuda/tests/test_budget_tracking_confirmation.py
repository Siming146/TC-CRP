"""CPU-only confirmation orchestration checks; no actual dataset training."""
import ast
import inspect
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from snn_cuda.experiments import run_budget_tracking_confirmation as runner
from snn_cuda.experiments import run_budget_tracking_pilot as pilot


class ConfirmationTests(unittest.TestCase):
    def test_unchanged_algorithm_and_frozen_sources(self):
        runner.verify_pilot_inputs()
        for name in ("load_data", "evaluate", "one_run"):
            old = inspect.getsource(getattr(pilot, name)).replace('OUT / "pilot"', 'OUT')
            new = inspect.getsource(getattr(runner, name))
            self.assertEqual(ast.dump(ast.parse(old)), ast.dump(ast.parse(new)))

    def test_fixed_grid(self):
        self.assertEqual(runner.SEEDS, (17, 29, 43))
        grid = [(m, d, s) for s in runner.SEEDS for d in runner.DATASETS for m in runner.METHODS]
        self.assertEqual(len(grid), 18)
        self.assertEqual(len(set(grid)), 18)
        self.assertEqual(grid[0], ("H2", "mnist", 17))
        self.assertEqual(grid[-1], ("S-H2", "fmnist", 43))
        self.assertNotEqual(runner.OUT, pilot.OUT / "pilot")

    def test_resume_new_seed_and_deadline(self):
        X = (torch.arange(16 * 784).reshape(16, 784) % 31).int()
        y, ids = torch.arange(16) % 10, torch.arange(16)

        def data(_, dataset, seed):
            return X, y, X[:4], y[:4], ids, ids[:4], {"synthetic": True, "seed": seed}

        with tempfile.TemporaryDirectory(prefix="bt-confirm-check-") as directory:
            root = Path(directory)
            with patch.object(runner, "OUT", root), patch.object(runner, "load_data", data), \
                    patch.object(torch.Tensor, "cuda", lambda self: self), \
                    patch.object(torch.cuda, "reset_peak_memory_stats"), \
                    patch.object(torch.cuda, "max_memory_allocated", return_value=0):
                self.assertEqual(runner.one_run(torch, "H2", "synthetic", 17, "test", time.time()),
                                 "wallclock_stop")
                dest = root / "H2/synthetic/seed_17"
                stopped = torch.load(dest / "resume.pt", weights_only=False)
                self.assertEqual(stopped["engine"]["J"], 0)
                self.assertFalse((dest / "result.json").exists())
                self.assertEqual(runner.one_run(torch, "H2", "synthetic", 17, "test", time.time() + 60),
                                 "complete")
                final = torch.load(dest / "resume.pt", weights_only=False)
                first = torch.load(dest / "budget_1920.pt", weights_only=False)["state"]
                first["metrics"] = []
                first["val_calls"] = first["probe_calls"] = 0
                torch.save(first, dest / "resume.pt")
                runner.one_run(torch, "H2", "synthetic", 17, "test", time.time() + 60)
                resumed = torch.load(dest / "resume.pt", weights_only=False)
                self.assertTrue(torch.equal(final["engine"]["W"], resumed["engine"]["W"]))
                self.assertTrue(torch.equal(final["engine"]["memory"], resumed["engine"]["memory"]))
                self.assertEqual([m["budget"] for m in resumed["metrics"]], [1920, 3840, 7680])
                self.assertEqual(resumed["test_calls"], 0)
                self.assertEqual(resumed["val_calls"], 3)

    def test_gate_requires_all_three_and_separates_feedback(self):
        with tempfile.TemporaryDirectory(prefix="bt-confirm-summary-") as directory:
            root = Path(directory)
            with patch.object(runner, "OUT", root):
                runner.write_json(root / "protocol.json", {"synthetic": True})
                for seed in runner.SEEDS:
                    for dataset in runner.DATASETS:
                        for method in runner.METHODS:
                            score = .80 + (.01 if dataset == "fmnist" and method != "H2" else 0)
                            value = {"status": "complete", "B": 100, "J": 100,
                                     "diagnostics": {"identity_max_error": 0, "rowsum_max_abs": 0},
                                     "test_calls": 0, "protocol_sha256": runner.sha(root / "protocol.json"),
                                     "metrics": [{"budget": 100, "val": {"accuracy": score}}]}
                            runner.write_json(root / method / dataset / ("seed_" + str(seed)) / "result.json", value)
                runner.summarize()
                summary = runner.read_json(root / "summary.json")
                self.assertTrue(summary["resource_gate_passed"])
                self.assertFalse(summary["feedback_gate_passed"])
                path = root / "S-H2/fmnist/seed_43/result.json"
                value = runner.read_json(path)
                value["metrics"][0]["val"]["accuracy"] = .79
                runner.write_json(path, value)
                runner.summarize()
                self.assertFalse(runner.read_json(root / "summary.json")["resource_gate_passed"])
                value["status"] = "not_reached"
                runner.write_json(path, value)
                runner.summarize()
                self.assertIsNone(runner.read_json(root / "summary.json")["resource_gate_passed"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
