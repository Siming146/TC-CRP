"""CPU checks for split_seed / order_seed isolation. No Fashion-MNIST training."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from snn_cuda.experiments import run_budget_tracking_split_order as runner
from snn_cuda.experiments import run_budget_tracking_pilot as pilot


class SplitOrderTests(unittest.TestCase):
    def test_diagonal_matches_saved_split_and_order(self):
        for seed, rel in ((2026, "pilot/H2/fmnist/seed_2026"),
                          (17, "confirmation_v1/H2/fmnist/seed_17")):
            source = runner.BASE / rel
            ids = torch.load(source / "split_ids.pt", map_location="cpu", weights_only=False)
            result = runner.read_json(source / "result.json")
            val, train, full = runner.split_pool(torch, 59000, seed)
            self.assertTrue(torch.equal(val, ids["val"]))
            self.assertTrue(torch.equal(train, ids["train"]))
            self.assertEqual(runner.tensor_sha(full), result["identity"]["split_sha"])
            perms = runner.epoch_perms(torch, 53100, seed, len(result["order_hashes"]))
            self.assertEqual([runner.tensor_sha(p) for p in perms], result["order_hashes"])

    def test_order_seed_is_position_perm_not_cache_rows(self):
        train_a = runner.split_pool(torch, 59000, 2026)[1]
        train_b = runner.split_pool(torch, 59000, 17)[1]
        perm_a = runner.epoch_perms(torch, 53100, 17, 1)[0]
        perm_b = runner.epoch_perms(torch, 53100, 17, 1)[0]
        self.assertTrue(torch.equal(perm_a, perm_b))
        self.assertFalse(torch.equal(train_a[perm_a], train_b[perm_b]))
        self.assertNotEqual(runner.tensor_sha(train_a), runner.tensor_sha(train_b))

    def test_grid_and_ids(self):
        self.assertEqual(len(runner.NEW_CELLS), 2)
        self.assertEqual(len(runner.REUSE_CELLS), 2)
        self.assertEqual(runner.cell_id("H2", 2026, 17), "H2/fmnist/split_2026/order_17")
        self.assertNotEqual(runner.OUT, pilot.OUT)

    def test_resume_keeps_split_and_order_identity(self):
        X = (torch.arange(16 * 784).reshape(16, 784) % 31).int()
        y, ids = torch.arange(16) % 10, torch.arange(16)

        def data(_, split_seed):
            ident = {"dataset": "synthetic", "split_seed": split_seed, "N_train": 16, "N_val": 4,
                     "feature_sha": "x", "label_sha": "y", "split_sha": "s",
                     "train_base_sha": "t", "cache_file_sha": "c",
                     "sample_id_kind": "synthetic"}
            return X, y, X[:4], y[:4], ids, ids[:4], ident

        with tempfile.TemporaryDirectory(prefix="bt-split-order-") as directory:
            root = Path(directory)
            with patch.object(runner, "OUT", root), patch.object(runner, "load_data", data), \
                    patch.object(torch.Tensor, "cuda", lambda self: self), \
                    patch.object(torch.cuda, "reset_peak_memory_stats"), \
                    patch.object(torch.cuda, "max_memory_allocated", return_value=0):
                self.assertEqual(
                    runner.one_run(torch, "H2", 2026, 17, "test", time.time()), "wallclock_stop")
                dest = runner.dest_dir("H2", 2026, 17)
                stopped = torch.load(dest / "resume.pt", weights_only=False)
                self.assertEqual(stopped["identity"]["split_seed"], 2026)
                self.assertEqual(stopped["identity"]["order_seed"], 17)
                self.assertEqual(
                    runner.one_run(torch, "H2", 2026, 17, "test", time.time() + 60), "complete")
                final = torch.load(dest / "resume.pt", weights_only=False)
                first = torch.load(dest / "budget_1920.pt", weights_only=False)["state"]
                first["metrics"] = []
                first["val_calls"] = first["probe_calls"] = 0
                torch.save(first, dest / "resume.pt")
                runner.one_run(torch, "H2", 2026, 17, "test", time.time() + 60)
                resumed = torch.load(dest / "resume.pt", weights_only=False)
                self.assertTrue(torch.equal(final["engine"]["W"], resumed["engine"]["W"]))
                self.assertEqual([m["budget"] for m in resumed["metrics"]], [1920, 3840, 7680])
                self.assertEqual(resumed["test_calls"], 0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
