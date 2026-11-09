"""CPU checks for the isolated S-H2-ada engine; no training, no CUDA."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import torch

from snn_cuda import budget_tracking_adaptive as ada
from snn_cuda import budget_tracking_pilot as pilot

torch.set_num_threads(2)

DIM = 784
K = 2
BOUND = 10 ** 9


def concentrated_votes(dim=DIM, k=K):
    """V giving calibrated demand exactly at capacity: all k gaps exceed one unit."""
    V = torch.zeros(1, dim, dtype=torch.int64)
    V[0, torch.arange(k)] = 1
    V[0, torch.arange(dim - k, dim)] = -1
    return V


def weak_votes(dim=DIM):
    """A single positive vote spreads calibration so only the top pair is justified."""
    V = torch.zeros(1, dim, dtype=torch.int64)
    V[0, 0] = 1
    return V


def drain(state, module, chunk=1):
    while state["pending"] is not None:
        module.commit(state, chunk)


class EngineEquivalenceTest(unittest.TestCase):
    def test_full_quota_engine_reproduces_the_incumbent_s_h2_engine(self):
        V = concentrated_votes()
        ref = pilot.initial_state("S-H2", rows=1, dim=DIM, k=K, bound=BOUND)
        alt = ada.initial_state("S-H2-ada", rows=1, dim=DIM, k=K, bound=BOUND)
        for state, module in ((ref, pilot), (alt, ada)):
            module.begin_batch(state, V)
            drain(state, module)
        report = ada.diagnostics(alt)
        self.assertEqual(report["rows_full_quota"], 1)
        self.assertEqual(report["kept_pairs"], report["proposed_pairs"])
        self.assertTrue(torch.equal(alt["W"], ref["W"]))
        self.assertTrue(torch.equal(alt["memory"], ref["memory"]))
        self.assertEqual(alt["J"], ref["J"])

    def test_adaptive_engine_matches_the_row_reference(self):
        generator = torch.Generator().manual_seed(20260920)
        V = torch.randint(-3, 4, (4, DIM), generator=generator, dtype=torch.int64)
        state = ada.initial_state("S-H2-ada", rows=4, dim=DIM, k=K, bound=BOUND)
        begin = pilot.initial_state("S-H2", rows=4, dim=DIM, k=K, bound=BOUND)
        begin["method"] = "S-H2-ada"
        W = begin["W"].clone()
        memory = begin["memory"].clone()
        ada.begin_batch(state, V)
        drain(state, ada, chunk=1)
        budget = ada.apply_S_adaptive("S-H2-ada", W, memory, V, K, BOUND)
        self.assertTrue(torch.equal(state["W"], W))
        self.assertTrue(torch.equal(state["memory"], memory))
        for key in ada.ADAPTIVE_KEYS:
            self.assertEqual(state[key], budget[key], key)
        self.assertEqual(state["J"], 2 * budget["kept_pairs"])


class WeakDemandTest(unittest.TestCase):
    def test_only_the_top_pair_is_justified_and_invariants_hold(self):
        V = weak_votes()
        state = ada.initial_state("S-H2-ada", rows=1, dim=DIM, k=K, bound=BOUND)
        ada.begin_batch(state, V)
        drain(state, ada)
        report = ada.diagnostics(state)
        self.assertEqual(report["proposed_pairs"], K)
        self.assertLess(report["kept_pairs"], report["proposed_pairs"])
        self.assertEqual(report["rows_full_quota"], 0)
        self.assertEqual(report["identity_max_error"], 0)
        self.assertEqual(report["rowsum_max_abs"], 0)
        self.assertEqual(state["J"], 2 * report["kept_pairs"])

    def test_interrupted_commit_keeps_the_frozen_prefix(self):
        """A budget checkpoint in mid-row must not change the kept pairs."""
        V = concentrated_votes()   # two kept pairs, so one commit cannot finish the row
        whole = ada.initial_state("S-H2-ada", rows=1, dim=DIM, k=K, bound=BOUND)
        ada.begin_batch(whole, V)
        drain(whole, ada)

        split = ada.initial_state("S-H2-ada", rows=1, dim=DIM, k=K, bound=BOUND)
        ada.begin_batch(split, V)
        ada.commit(split, 1)
        self.assertIsNotNone(split["pending"])
        while split["pending"] is not None:
            ada.commit(split, 1)
        self.assertTrue(torch.equal(whole["W"], split["W"]))
        self.assertTrue(torch.equal(whole["memory"], split["memory"]))
        self.assertEqual(whole["J"], split["J"])
        self.assertEqual(ada.diagnostics(split)["kept_pairs"], ada.diagnostics(whole)["kept_pairs"])


if __name__ == "__main__":
    unittest.main()
