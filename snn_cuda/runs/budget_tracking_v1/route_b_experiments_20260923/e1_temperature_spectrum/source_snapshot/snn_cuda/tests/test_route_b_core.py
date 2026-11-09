"""Synthetic CPU checks for the route-B core (2026-09-23).

No dataset, no training run and no model evaluation is involved. The checks are:

1. the ``rank`` selector reproduces the frozen ``topk_pairs`` bit-wise;
2. the ``random`` selector reproduces the frozen P3 ``random_pairs`` bit-wise
   for the same generator seed;
3. the ``temperature`` selector approaches the ranked selector as tau -> 0;
4. the ``temperature`` selector approaches the uniform selector as tau grows;
5. invariants: disjoint endpoints, zero row sums, one change per coordinate and
   batch, integer weights, even cumulative J;
6. the proposed / kept / dropped accounting matches a hand-computed bound case;
7. serialisation round-trips every state component;
8. under a tight bound the driver reports ``not_reached`` instead of fabricating
   a budget it cannot reach, and each row still respects the bound;
9. the H2 memory identity holds on a synthetic stream.
"""
from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from snn_cuda.route_b_core import (RouteBCore, advance_to_next_point, temperature_pairs)
from snn_cuda.pairing import topk_pairs
from snn_cuda.random_pair_control_core import random_pairs
from snn_cuda.tc_crp_core import centered_demand, vote_batch


def _votes(xb, yb, w_cpu):
    return vote_batch(xb, yb, w_cpu)[0]


# ------------------------------------------------------- 1-2: selector parity

def test_rank_selector_matches_the_frozen_pairing():
    generator = torch.Generator().manual_seed(11)
    signal = torch.randint(-9, 10, (24,), generator=generator, dtype=torch.int64)
    weights = torch.randint(-2, 3, (24,), generator=generator, dtype=torch.int32)
    core = RouteBCore("A", 2, 24, 4, bound=2**30)
    plus, minus = core._select(signal, weights)
    ref_plus, ref_minus = topk_pairs(signal, weights, 2**30, 4)
    assert torch.equal(plus, ref_plus) and torch.equal(minus, ref_minus)


def test_random_selector_matches_the_frozen_random_core():
    for seed in (3, 5):
        signal = torch.zeros(32, dtype=torch.int64)
        weights = torch.zeros(32, dtype=torch.int32)
        core = RouteBCore("RAND", 2, 32, 4, pair_seed=seed)
        plus, minus = core._select(signal, weights)
        ref_plus, ref_minus = random_pairs(signal, weights, 10**9, 4,
                                           torch.Generator().manual_seed(seed))
        assert torch.equal(plus, ref_plus) and torch.equal(minus, ref_minus)


# ------------------------------------------- 3-4: temperature limits

def test_small_temperature_approaches_the_ranked_selector():
    dim, k = 64, 8
    agreement = 0
    trials = 40
    for trial in range(trials):
        signal = torch.randn(dim, generator=torch.Generator().manual_seed(trial)) * 5
        weights = torch.zeros(dim, dtype=torch.int32)
        plus, minus = temperature_pairs(signal, weights, 10**9, k, 0.005,
                                        torch.Generator().manual_seed(100 + trial))
        ref_plus, ref_minus = topk_pairs(signal, weights, 10**9, k)
        agree = (set(plus.tolist()) == set(ref_plus.tolist())
                 and set(minus.tolist()) == set(ref_minus.tolist()))
        agreement += int(agree)
    assert agreement >= int(0.7 * trials)


def test_large_temperature_spreads_across_the_signal_range():
    dim, k = 128, 8
    signal = torch.linspace(-1.0, 1.0, dim)
    weights = torch.zeros(dim, dtype=torch.int32)
    picked = set()
    for trial in range(30):
        plus, _ = temperature_pairs(signal, weights, 10**9, k, 1e6,
                                    torch.Generator().manual_seed(200 + trial))
        picked.update(plus.tolist())
    # uniform sampling should reach well beyond the top-k block
    assert len(picked) > 3 * k
    assert min(picked) < dim - k


# ----------------------------------------------------------- 5: invariants

def test_invariants_hold_on_a_synthetic_stream():
    generator = torch.Generator().manual_seed(7)
    x = torch.randint(0, 4, (256, 32), dtype=torch.int32, generator=generator)
    y = torch.randint(0, 4, (256,), dtype=torch.int64, generator=generator)
    for method, tau in (("A", None), ("CUM", None), ("H2", None), ("RAND", None),
                        ("TAU", 0.3)):
        core = RouteBCore(method, 4, 32, 4, bound=10**9, tau=tau,
                          pair_seed=1234 if method in ("RAND", "TAU") else None)
        order = torch.Generator().manual_seed(9)
        state = dict(perm=None, cursor=0, epoch=0, samples_seen=0, order_hashes=[],
                     metrics=[], vote_calls=0)
        config = dict(points=[64, 128], batch=32, epochs_max=4, classes=4, dim=32,
                      k=4, bound=10**9)
        status, state = advance_to_next_point(core, order, x, y, config, state, _votes)
        assert status == "checkpoint"
        core.check_invariants()
        assert core.J % 2 == 0 and core.J == 64
        status, state = advance_to_next_point(core, order, x, y, config, state, _votes)
        assert status in ("checkpoint", "not_reached")
        core.check_invariants()
        if core.pending is not None:
            pairs = core.pending["pairs"]
            endpoints = torch.cat((pairs[:, 0] * 32 + pairs[:, 1],
                                   pairs[:, 0] * 32 + pairs[:, 2]))
            assert endpoints.unique().numel() == endpoints.numel()
        assert int(core.W.to(torch.int64).sum(1).abs().max()) == 0


# ------------------------------------------------------------ 6: accounting

def test_accounting_matches_a_hand_computed_bound_case():
    dim, k = 16, 4
    signal = torch.zeros(dim, dtype=torch.int64)
    weights = torch.zeros(dim, dtype=torch.int32)
    weights[0] = 5                      # first ranked coordinate already at the bound
    core = RouteBCore("A", 2, dim, k, bound=5)
    core.W[0, 0] = 5                    # the first ranked positive endpoint is at the bound
    votes = torch.ones(2, dim, dtype=torch.int64)
    core.begin_batch(votes)
    assert core.stats["proposed_pairs"] == 2 * k
    assert core.stats["kept_pairs"] == 2 * k - 1
    assert core.stats["dropped_pairs"] == 1
    assert core.stats["active_row_steps"] == 2
    assert core.stats["zero_vote_row_steps"] == 0


# --------------------------------------------------------- 7: serialisation

def test_serialisation_round_trip_preserves_everything():
    core = RouteBCore("TAU", 3, 32, 4, bound=10**9, tau=1.0, pair_seed=77)
    votes = torch.randint(-2, 3, (3, 32), dtype=torch.int64)
    core.begin_batch(votes)
    core.advance(4)
    restored = RouteBCore.from_state_dict(core.state_dict())
    assert torch.equal(restored.W, core.W)
    assert restored.J == core.J and restored.batches_started == core.batches_started
    assert restored.stats == core.stats
    assert torch.equal(restored.pending["pairs"], core.pending["pairs"])
    assert restored.pending["cursor"] == core.pending["cursor"]
    assert hashlib_state(restored) == hashlib_state(core)


def hashlib_state(core):
    return core.generator.get_state().numpy().tobytes()


# ------------------------------------------------------ 8: tight bound stops

def test_tight_bound_reports_not_reached_without_breaking_the_bound():
    generator = torch.Generator().manual_seed(21)
    x = torch.randint(0, 4, (256, 32), dtype=torch.int32, generator=generator)
    y = torch.randint(0, 4, (256,), dtype=torch.int64, generator=generator)
    core = RouteBCore("A", 4, 32, 4, bound=2)
    order = torch.Generator().manual_seed(5)
    state = dict(perm=None, cursor=0, epoch=0, samples_seen=0, order_hashes=[],
                 metrics=[], vote_calls=0)
    config = dict(points=[100000], batch=32, epochs_max=3, classes=4, dim=32, k=4, bound=2)
    status, state = advance_to_next_point(core, order, x, y, config, state, _votes)
    assert status == "not_reached"
    assert core.J < 100000
    core.check_invariants()
    assert int(core.W.abs().max()) <= 2
    assert core.stats["dropped_pairs"] > 0


# ------------------------------------------------------------ 9: H2 identity

def test_h2_memory_identity_on_a_synthetic_stream():
    generator = torch.Generator().manual_seed(31)
    x = torch.randint(0, 4, (192, 24), dtype=torch.int32, generator=generator)
    y = torch.randint(0, 3, (192,), dtype=torch.int64, generator=generator)
    core = RouteBCore("H2", 3, 24, 3, bound=10**9)
    order = torch.Generator().manual_seed(3)
    demand = torch.zeros(3, 24, dtype=torch.int64)
    state = dict(perm=None, cursor=0, epoch=0, samples_seen=0, order_hashes=[],
                 metrics=[], vote_calls=0)
    config = dict(points=[96, 192], batch=32, epochs_max=4, classes=3, dim=24, k=3,
                  bound=10**9)
    while len(state["metrics"]) < 2:
        if core.pending is None and (state["perm"] is None or state["cursor"] == len(y)):
            if state["epoch"] >= config["epochs_max"]:
                break
            state["perm"] = torch.randperm(len(y), generator=order)
            state["epoch"] += 1
            state["cursor"] = 0
        if core.pending is None:
            idx = state["perm"][state["cursor"]:state["cursor"] + 32]
            votes = _votes(x[idx], y[idx], core.W)
            demand = demand + centered_demand(votes)
            core.begin_batch(votes)
            state["cursor"] += len(idx)
        target = config["points"][len(state["metrics"])]
        core.advance(target)
        if core.J == target:
            assert torch.equal(core.memory, demand - core.W.to(torch.int64))
            state["metrics"].append(dict(J=target))


def test_invalid_configurations_are_rejected():
    with pytest.raises(ValueError):
        RouteBCore("RAND", 3, 16, 4, pair_seed=None)          # needs a pair seed
    with pytest.raises(ValueError):
        RouteBCore("TAU", 3, 16, 4, tau=None, pair_seed=1)    # needs a tau
    with pytest.raises(ValueError):
        RouteBCore("A", 3, 16, 9)                             # k > floor(d/2)
    core = RouteBCore("A", 3, 16, 4)
    with pytest.raises(ValueError):
        core.advance(3)                                       # odd budget
    state = core.state_dict()
    state["schema"] = "other"
    with pytest.raises(ValueError):
        RouteBCore.from_state_dict(state)
