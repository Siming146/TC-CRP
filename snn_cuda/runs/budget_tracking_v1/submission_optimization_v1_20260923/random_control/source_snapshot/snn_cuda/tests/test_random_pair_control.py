"""Synthetic CPU checks for the P3 RAND ablation (gpt_plan.md V2.6 section 6.7).

Every check uses small synthetic tensors on CPU. No dataset, no training run and
no model evaluation is involved. The eight groups below follow the plan:

1. disjoint endpoints, at most one change per coordinate and batch, integers and
   zero row sums, at most k pairs per row and batch;
2. V = 0 never acts and never consumes a permutation; a nonzero constant V acts;
3. the bound drops whole pairs with no replacement; odd or exhausted budgets;
4. two unit actions per pair, the cumulative J cap, class-then-index prefix
   semantics;
5. the dedicated pairing RNG neither perturbs nor is perturbed by the data-order
   RNG, and identical states reproduce bitwise;
6. a full run and a run resumed across three budget points and inside a batch
   agree on W, J, pending, RNG and the sample cursor;
7. votes and scores match the frozen reference inside the safe integer range,
   and unsafe inputs are rejected;
8. the runner refuses to start without approval, on a protocol hash mismatch, on
   a second concurrent lock, after the wall-clock window closed, and on a
   repeated test receipt.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from snn_cuda.random_pair_control_core import (RandomPairCore, advance_to_next_point,
                                               pair_seed_for, random_pairs, tensor_sha)
from snn_cuda.tc_crp_core import centered_demand, vote_batch
from snn_cuda.experiments import run_publication_v22
from snn_cuda.experiments import run_random_pair_control_v1 as runner


def _votes(xb, yb, w_cpu):
    return vote_batch(xb, yb, w_cpu)[0]


# ------------------------------------------------------------ group 1 and 4

def test_pairs_are_disjoint_conserved_and_counted():
    core = RandomPairCore(classes=3, dim=16, k=4, pair_seed=pair_seed_for(101))
    votes = torch.randint(-3, 4, (3, 16), dtype=torch.int64)
    votes[0] = 0
    core.begin_batch(votes)
    pairs = core.pending["pairs"]
    assert pairs.shape[1] == 3
    classes = pairs[:, 0]
    assert bool((classes[1:] >= classes[:-1]).all())  # class-major order
    for cls in classes.unique().tolist():
        selected = pairs[classes == cls]
        assert len(selected) <= 4
        endpoints = torch.cat((selected[:, 1], selected[:, 2]))
        assert endpoints.unique().numel() == endpoints.numel()  # disjoint endpoints
    # row 0 had V = 0 and produced nothing
    assert 0 not in classes.tolist()
    while core.pending is not None:
        core.advance(core.J + 2 * len(core.pending["pairs"]))
    assert int(core.W.sum(1).abs().max()) == 0          # zero row sums
    assert core.W.dtype == torch.int32                  # integer weights
    assert int(core.W.abs().max()) <= 1                 # one unit per coordinate per batch
    assert core.J == 2 * int(pairs.shape[0])


def test_prefix_commits_two_units_per_pair_in_order():
    core = RandomPairCore(classes=2, dim=16, k=4, pair_seed=pair_seed_for(307))
    core.begin_batch(torch.ones(2, 16, dtype=torch.int64))
    pairs = core.pending["pairs"].clone()
    assert int(core.advance(2)) == 2 and core.J == 2
    c0, p0, m0 = (int(v) for v in pairs[0])
    assert int(core.W[c0, p0]) == 1 and int(core.W[c0, m0]) == -1
    assert core.pending["cursor"] == 1
    assert int(core.advance(2 * len(pairs))) == 2 * (len(pairs) - 1)
    assert core.J == 2 * len(pairs)
    assert core.pending is None
    assert core.advance(core.J) == 0                    # zero remaining budget commits nothing
    with pytest.raises(ValueError):
        core.advance(3)                                 # odd budget rejected
    with pytest.raises(ValueError):
        core.advance(core.J - 2)                        # cannot go backwards


# ------------------------------------------------------------------- group 2

def test_zero_votes_do_not_consume_the_pair_rng_and_constant_votes_act():
    silent = torch.zeros(3, 16, dtype=torch.int64)
    core = RandomPairCore(3, 16, 4, pair_seed=pair_seed_for(211))
    before = core.pair_rng_sha()
    core.begin_batch(silent)
    assert core.pending is None
    assert core.pair_rng_sha() == before                # nothing drawn for V = 0 rows

    constant = torch.full((3, 16), 7, dtype=torch.int64)
    core.begin_batch(constant)
    assert core.pending is not None                     # nonzero constant V still acts
    assert core.pair_rng_sha() != before

    # Skipping a silent batch leaves the following actions identical.
    a = RandomPairCore(3, 16, 4, pair_seed=pair_seed_for(401))
    b = RandomPairCore(3, 16, 4, pair_seed=pair_seed_for(401))
    b.begin_batch(silent)
    for row in (constant, constant):
        a.begin_batch(row)
        b.begin_batch(row)
        a.advance(a.J + 2 * len(a.pending["pairs"]))
        b.advance(b.J + 2 * len(b.pending["pairs"]))
    assert torch.equal(a.W, b.W) and a.J == b.J


# ------------------------------------------------------------------- group 3

def test_bound_drops_whole_pairs_without_resampling():
    dim, k = 8, 2
    order = torch.randperm(dim, generator=torch.Generator().manual_seed(5))
    weights = torch.zeros(dim, dtype=torch.int32)
    weights[int(order[0])] = 1                          # first plus endpoint at the bound
    plus, minus = random_pairs(torch.zeros(dim, dtype=torch.int64), weights, bound=1, k=k,
                               generator=torch.Generator().manual_seed(5))
    assert plus.tolist() == [int(order[1])]             # dropped, not replaced or reordered
    assert minus.tolist() == [int(order[dim - k + 1])]
    core = RandomPairCore(2, dim, 2, bound=1, pair_seed=5)
    core.W[0, int(order[0])] = 1
    core.begin_batch(torch.ones(2, dim, dtype=torch.int64))
    pending = core.pending["pairs"]
    row0 = pending[pending[:, 0] == 0]
    assert int(order[0]) not in row0[:, 1].tolist()
    assert row0[:, 1].tolist() == [int(order[1])]


# ------------------------------------------------------------------- group 5

def test_pair_rng_and_order_rng_are_independent():
    first = torch.Generator().manual_seed(101)
    second = torch.Generator().manual_seed(101)
    core = RandomPairCore(2, 16, 4, pair_seed=pair_seed_for(101))
    orders_a = [torch.randperm(32, generator=first) for _ in range(3)]
    orders_b = [torch.randperm(32, generator=second) for _ in range(3)]
    core.begin_batch(torch.ones(2, 16, dtype=torch.int64))   # consumes permutations
    orders_b_after = [torch.randperm(32, generator=second) for _ in range(2)]
    orders_a_after = [torch.randperm(32, generator=first) for _ in range(2)]
    assert all(torch.equal(x, y) for x, y in zip(orders_a, orders_b))
    assert all(torch.equal(x, y) for x, y in zip(orders_a_after, orders_b_after))


def test_same_seed_and_state_reproduce_bitwise():
    def build():
        core = RandomPairCore(3, 32, 4, pair_seed=pair_seed_for(211))
        votes = (torch.arange(3 * 32).reshape(3, 32) % 5) - 2
        core.begin_batch(votes.to(torch.int64))
        while core.pending is not None:
            core.advance(core.J + 2 * len(core.pending["pairs"]))
        return core

    first, second = build(), build()
    assert torch.equal(first.W, second.W)
    assert first.J == second.J and first.pair_rng_sha() == second.pair_rng_sha()
    restored = RandomPairCore.from_state_dict(first.state_dict())
    assert torch.equal(restored.W, first.W) and restored.pair_rng_sha() == first.pair_rng_sha()
    third = RandomPairCore(3, 32, 4, pair_seed=pair_seed_for(307))
    third.begin_batch(torch.ones(3, 32, dtype=torch.int64))
    a = RandomPairCore(3, 32, 4, pair_seed=pair_seed_for(211))
    b = RandomPairCore(3, 32, 4, pair_seed=pair_seed_for(307))
    votes = torch.ones(3, 32, dtype=torch.int64)
    a.begin_batch(votes)
    b.begin_batch(votes)
    assert not torch.equal(a.pending["pairs"], b.pending["pairs"])


# ------------------------------------------------------------------- group 6

def _synthetic_cell(points=(40, 80, 120)):
    generator = torch.Generator().manual_seed(7)
    x = torch.randint(0, 4, (200, 16), dtype=torch.int32, generator=generator)
    y = torch.randint(0, 3, (200,), dtype=torch.int64, generator=generator)
    config = dict(classes=3, dim=16, k=4, bound=10**9, batch=32, epochs_max=20,
                  points=list(points), reserve_seconds=30)
    return x, y, config


def _new_state(seed=503):
    return dict(identity={"dataset": "synthetic", "seed": seed}, protocol_sha256="synthetic",
                epoch=0, cursor=0, perm=None, samples_seen=0, order_hashes=[], metrics=[],
                vote_calls=0, elapsed_seconds=0.0)


def _snapshot(core, state):
    return dict(W=core.W.clone(), J=core.J, rng=core.pair_rng_sha(),
                pending=deepcopy(core.pending), cursor=state["cursor"],
                perm=None if state["perm"] is None else state["perm"].clone(),
                samples_seen=state["samples_seen"], epoch=state["epoch"])


def test_full_run_matches_resumed_run_across_points_and_inside_a_batch():
    x, y, config = _synthetic_cell()

    def new_core():
        return RandomPairCore(3, 16, 4, 10**9, pair_seed=pair_seed_for(503))

    # Full uninterrupted run, one snapshot per budget point.
    order_full = torch.Generator().manual_seed(503)
    core_full = new_core()
    state_full = _new_state()
    snaps_full = []
    while len(state_full["metrics"]) < len(config["points"]):
        status, state_full = advance_to_next_point(core_full, order_full, x, y, config,
                                                   state_full, _votes)
        assert status == "checkpoint"
        state_full["metrics"].append(dict(J=core_full.J))
        snaps_full.append(_snapshot(core_full, state_full))
    assert snaps_full[0]["pending"] is not None      # the first point sits inside a batch

    # Stop at the first point, serialise, and resume from the saved state.
    order_partial = torch.Generator().manual_seed(503)
    core_partial = new_core()
    state_partial = _new_state()
    status, state_partial = advance_to_next_point(core_partial, order_partial, x, y, config,
                                                  state_partial, _votes)
    assert status == "checkpoint"
    state_partial["metrics"].append(dict(J=core_partial.J))
    saved = dict(core=core_partial.state_dict(), order_rng=order_partial.get_state(),
                 state=deepcopy(state_partial))

    resumed = RandomPairCore.from_state_dict(saved["core"])
    order_resumed = torch.Generator().manual_seed(0)
    order_resumed.set_state(saved["order_rng"])
    state_resumed = deepcopy(saved["state"])
    snaps_resumed = [_snapshot(resumed, state_resumed)]
    while len(state_resumed["metrics"]) < len(config["points"]):
        status, state_resumed = advance_to_next_point(resumed, order_resumed, x, y, config,
                                                      state_resumed, _votes)
        assert status == "checkpoint"
        state_resumed["metrics"].append(dict(J=resumed.J))
        snaps_resumed.append(_snapshot(resumed, state_resumed))

    assert len(snaps_resumed) == len(snaps_full)
    for resumed_snap, full_snap in zip(snaps_resumed, snaps_full):
        assert resumed_snap["J"] == full_snap["J"]
        assert resumed_snap["rng"] == full_snap["rng"]
        assert torch.equal(resumed_snap["W"], full_snap["W"])
        assert resumed_snap["samples_seen"] == full_snap["samples_seen"]
        assert resumed_snap["cursor"] == full_snap["cursor"]
        assert resumed_snap["epoch"] == full_snap["epoch"]
        assert torch.equal(resumed_snap["perm"], full_snap["perm"])
        if full_snap["pending"] is None:
            assert resumed_snap["pending"] is None
        else:
            assert torch.equal(resumed_snap["pending"]["pairs"], full_snap["pending"]["pairs"])
            assert resumed_snap["pending"]["cursor"] == full_snap["pending"]["cursor"]


def test_epoch_limit_reports_not_reached():
    x, y, config = _synthetic_cell(points=(10**9,))
    config["epochs_max"] = 1
    order_generator = torch.Generator().manual_seed(1)
    core = RandomPairCore(3, 16, 4, 10**9, pair_seed=pair_seed_for(101))
    state = _new_state()
    status, state = advance_to_next_point(core, order_generator, x, y, config, state, _votes)
    assert status == "not_reached"


def test_deadline_stop_is_reported_before_evaluation():
    x, y, config = _synthetic_cell(points=(40,))
    config["deadline"] = 10.0
    truth = {"t": 0.0}

    def clock():
        return truth["t"]

    order_generator = torch.Generator().manual_seed(1)
    core = RandomPairCore(3, 16, 4, 10**9, pair_seed=pair_seed_for(101))
    state = _new_state()
    truth["t"] = 100.0
    status, _ = advance_to_next_point(core, order_generator, x, y, config, state, _votes, clock)
    assert status == "wallclock_stop"


# ------------------------------------------------------------------- group 7

def test_votes_and_scores_match_the_frozen_reference_and_reject_unsafe_inputs():
    generator = torch.Generator().manual_seed(3)
    x = torch.randint(0, 5, (17, 12), dtype=torch.int32, generator=generator)
    y = torch.randint(0, 3, (17,), dtype=torch.int64, generator=generator)
    w = torch.randint(-3, 4, (3, 12), dtype=torch.int32, generator=generator)
    w = w - w.sum(1, keepdim=True).to(torch.int32)
    assert torch.equal(vote_batch(x, y, w)[0], run_publication_v22.vote_batch(x, y, w, margin=1)[0])
    with pytest.raises(OverflowError):
        centered_demand(torch.full((3, 12), torch.iinfo(torch.int64).max // 2, dtype=torch.int64))
    with pytest.raises(ValueError):
        RandomPairCore(3, 12, 4, pair_seed=1).begin_batch(torch.zeros(3, 12))
    with pytest.raises(ValueError):
        RandomPairCore(3, 12, 4, bound=torch.iinfo(torch.int32).max + 1, pair_seed=1)
    with pytest.raises(ValueError):
        RandomPairCore(3, 12, 8, pair_seed=1)           # k > floor(d/2)
    with pytest.raises(ValueError):
        RandomPairCore(3, 12, 4)                        # RAND needs a dedicated pair seed


# ------------------------------------------------------------------- group 8

def test_runner_refuses_unapproved_or_mismatched_runs(tmp_path: Path):
    protocol = {"source_sha256": {}, "run_order": []}
    with pytest.raises(RuntimeError):
        runner.require_approval(protocol, tmp_path / "absent.json", protocol_path=tmp_path / "p.json")

    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text("{}\n", encoding="utf-8")
    approval_path = tmp_path / "approval.json"
    approval_path.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError):
        runner.require_approval(protocol, approval_path, protocol_path=protocol_path)

    approval_path.write_text(__import__("json").dumps({
        "approved": True, "protocol_sha256": "wrong", "max_training_cells": 10,
        "max_wall_seconds": 3600, "max_validation_points": 30, "max_test_evaluations": 10,
        "user_instruction": "test"}), encoding="utf-8")
    with pytest.raises(RuntimeError):
        runner.require_approval(protocol, approval_path, protocol_path=protocol_path)


def test_runner_lock_deadline_and_receipts(tmp_path: Path):
    lock_path = tmp_path / "stage.lock"
    with runner.stage_lock(lock_path):
        with pytest.raises(OSError):
            with runner.stage_lock(lock_path):
                pass

    runner.check_deadline(deadline=1000.0, reserve_seconds=30, clock=lambda: 900.0)
    with pytest.raises(RuntimeError):
        runner.check_deadline(deadline=1000.0, reserve_seconds=30, clock=lambda: 980.0)

    ledger = {}
    assert runner.claim_test_receipt(ledger, "mnist/seed_101") == "started"
    with pytest.raises(RuntimeError):
        runner.claim_test_receipt(ledger, "mnist/seed_101")
    ledger["test_receipts"]["mnist/seed_101"] = "complete"
    assert runner.claim_test_receipt(ledger, "mnist/seed_101") == "complete"
