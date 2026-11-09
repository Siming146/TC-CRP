"""Synthetic CPU correctness checks; no dataset loading or training runners."""
import io
import itertools
from unittest.mock import patch

import pytest
import torch

from snn_cuda.tc_crp_core import (
    METHODS, TCCRPCore, centered_demand, scores_of, unique_predictions, vote_batch,
)
from snn_cuda.pairing import topk_pairs
from snn_cuda.experiments.run_publication_v22 import (
    apply_A, apply_H2, h1_update_from_V, vote_batch as legacy_votes,
)
from snn_cuda.experiments.run_publication_v23 import apply_CUM


@pytest.fixture(autouse=True)
def cpu_only():
    with patch.object(torch.Tensor, "cuda", side_effect=AssertionError("CUDA forbidden")), \
            patch("torch.cuda.init", side_effect=AssertionError("CUDA forbidden")):
        yield


def finish(core):
    core.advance(core.J + 2 * core.config["classes"] * core.config["k"])
    assert core.pending is None


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("classes,dim,k,bound", [(2, 4, 2, 1), (3, 9, 4, 2), (11, 14, 3, 10**9)])
def test_full_batches_match_historical_operators(method, classes, dim, k, bound):
    rng = torch.Generator().manual_seed(309)
    core = TCCRPCore(method, classes, dim, k, bound)
    w = core.W.clone()
    memory = torch.zeros_like(w, dtype=torch.int64)
    total = torch.zeros_like(memory)
    j = 0
    for t in range(25):
        v = torch.randint(-3, 4, w.shape, generator=rng)
        if t % 5 == 0:
            v[0] = 0  # Inactive even if that row has old memory.
        if t % 7 == 0:
            v[-1] = 2  # Active although U=0.
        total += h1_update_from_V(v)
        before = core.W.clone()
        core.begin_batch(v)
        finish(core)
        if method == "A":
            budget = apply_A(w, v, k, bound)
        else:
            budget = (apply_H2 if method == "H2" else apply_CUM)(w, memory, v, k, bound)
            assert torch.equal(core.memory, memory)
            assert torch.equal(core.memory, total - core.W if method == "H2" else total)
        j += budget["final_update_l1"]
        assert torch.equal(core.W, w)
        assert core.J == j
        assert int((core.W - before).abs().max()) <= 1
        core.check_invariants()


@pytest.mark.parametrize("method", METHODS)
def test_serialized_resume_at_every_pair_and_memory_identity(method):
    rng = torch.Generator().manual_seed(81)
    core = TCCRPCore(method, 3, 8, 3, bound=2)
    unbroken = TCCRPCore(method, 3, 8, 3, bound=2)
    demand_sum = torch.zeros(3, 8, dtype=torch.int64)
    random_state = torch.get_rng_state().clone()
    for _ in range(12):
        v = torch.randint(-4, 5, (3, 8), generator=rng)
        demand_sum += centered_demand(v)
        for obj in (core, unbroken):
            obj.begin_batch(v)
        finish(unbroken)
        while core.pending is not None:
            # A cap equal to J must not consume actions or reincorporate U.
            assert core.advance(core.J) == 0
            target = core.J + 2
            assert core.advance(target) == 2
            assert core.J == target
            core.check_invariants()
            if method != "A":
                expected = demand_sum - core.W if method == "H2" else demand_sum
                assert torch.equal(core.memory, expected)
            stream = io.BytesIO()
            torch.save(core.state_dict(), stream)
            stream.seek(0)
            core = TCCRPCore.from_state_dict(torch.load(stream, weights_only=True, map_location="cpu"))
        assert torch.equal(core.W, unbroken.W)
        assert core.J == unbroken.J
        if method != "A":
            assert torch.equal(core.memory, unbroken.memory)
    assert torch.equal(random_state, torch.get_rng_state())


@pytest.mark.parametrize("method", METHODS)
def test_zero_constant_ties_saturation_and_duplicate_begin(method):
    core = TCCRPCore(method, 2, 6, 2, bound=1)
    core.begin_batch(torch.zeros(2, 6, dtype=torch.int64))
    assert core.pending is None and core.J == 0
    core.begin_batch(torch.ones(2, 6, dtype=torch.int64))
    assert core.pending["pairs"].tolist() == [[0, 0, 4], [0, 1, 5], [1, 0, 4], [1, 1, 5]]
    memory = None if core.memory is None else core.memory.clone()
    with pytest.raises(RuntimeError):
        core.begin_batch(torch.ones(2, 6, dtype=torch.int64))
    if memory is not None:
        assert torch.equal(memory, core.memory)
    finish(core)
    assert core.J == 8
    # Use a strongly ordered current vote: the same proposed endpoints saturate.
    v = torch.tensor([[100, 90, 8, 3, -90, -100]] * 2)
    before = core.W.clone()
    core.begin_batch(v)
    finish(core)
    assert torch.equal(before, core.W) and core.J == 8
    core.check_invariants()


@pytest.mark.parametrize("classes", [2, 3, 11])
def test_votes_and_unique_decoding_match_legacy(classes):
    rng = torch.Generator().manual_seed(classes)
    x = torch.randint(0, 1025, (13, 8), generator=rng)
    y = torch.arange(13) % classes
    for w in (torch.zeros(classes, 8, dtype=torch.int32),
              torch.randint(-3, 4, (classes, 8), generator=rng, dtype=torch.int32)):
        v, rival, bad = vote_batch(x, y, w)
        old = legacy_votes(x, y, w, margin=1)
        assert torch.equal(v, old[0])
        assert torch.equal(rival, old[3])
        assert torch.equal(bad, old[4])
        assert torch.equal(v.sum(0), torch.zeros(8, dtype=torch.int64))
    zero_w = torch.zeros(classes, 8, dtype=torch.int32)
    assert unique_predictions(x, zero_w).tolist() == [-1] * 13
    _, rival, bad = vote_batch(x, y, zero_w)
    assert rival.tolist() == [1 if int(label) == 0 else 0 for label in y]
    assert bool(bad.all())
    empty = vote_batch(x[:0], y[:0], zero_w)
    assert not bool(empty[0].any()) and empty[1].numel() == 0


@pytest.mark.parametrize("dim,k", [(4, 1), (4, 2), (6, 1), (6, 2), (6, 3)])
def test_unbounded_oracle_by_exhaustive_small_action_sets(dim, k):
    vectors = list(itertools.product((-1, 0, 1), repeat=dim))
    actions = torch.tensor([a for a in vectors if sum(a) == 0 and sum(abs(x) for x in a) <= 2 * k])
    w = torch.zeros(dim, dtype=torch.int32)
    for values in vectors:
        g = torch.tensor(values)
        p, m = topk_pairs(g, w, bound=10, k=k)
        actual = g[p].sum() - g[m].sum()
        assert int(actual) == int((actions @ g).max())


def test_bound_and_prefix_counterexamples_to_overclaiming_optimality():
    g = torch.tensor([10, 9, 8, 3, 2, 1])
    p, m = topk_pairs(g, torch.tensor([0, 0, 1, 0, -1, 0]), bound=1, k=2)
    assert (p.tolist(), m.tolist()) == ([1], [5])
    assert int(g[p].sum() - g[m].sum()) == 8 < int(g[0] - g[5])
    p, m = topk_pairs(g, torch.zeros(6, dtype=torch.int32), bound=10, k=2)
    assert int(g[p[0]] - g[m[0]]) == 8 < int(g[0] - g[5])


@pytest.mark.parametrize("method", ["CUM", "H2"])
def test_zero_current_vote_gates_nonzero_memory_not_an_unconditional_oracle(method):
    core = TCCRPCore(method, 2, 6, 2, bound=10)
    core.begin_batch(torch.tensor([[10, 9, 8, 3, 2, 1]] * 2))
    finish(core)
    g = core.memory[0].clone()
    p, m = topk_pairs(g, core.W[0], bound=10, k=2)
    assert int(g[p].sum() - g[m].sum()) > 0
    before, old_j, memory = core.W.clone(), core.J, core.memory.clone()
    core.begin_batch(torch.zeros(2, 6, dtype=torch.int64))
    finish(core)
    assert torch.equal(core.W, before) and core.J == old_j
    assert torch.equal(core.memory, memory)


def test_j_counts_writes_not_final_weight_norm():
    core = TCCRPCore("A", 2, 4, 1)
    v = torch.tensor([[4, 3, 2, 1], [4, 3, 2, 1]])
    for votes in (v, -v):
        core.begin_batch(votes)
        finish(core)
    assert core.J == 8 and int(core.W.abs().sum()) == 0


@pytest.mark.parametrize("kwargs", [dict(k=0), dict(k=4), dict(k=True), dict(classes=1),
                                    dict(bound=0), dict(bound=2**31), dict(method="S-H2")])
def test_invalid_configuration(kwargs):
    config = dict(method="A", classes=2, dim=6, k=2, bound=3)
    config.update(kwargs)
    with pytest.raises(ValueError):
        TCCRPCore(**config)


def test_invalid_votes_labels_and_overflow_are_rejected_before_mutation():
    core = TCCRPCore("H2", 2, 6, 2)
    for v, exception in ((torch.ones(2, 6), ValueError),
                         (torch.ones(2, 7, dtype=torch.int64), ValueError),
                         (torch.full((2, 6), -(2**63), dtype=torch.int64), OverflowError),
                         (torch.full((2, 6), 2**62, dtype=torch.int64), OverflowError)):
        with pytest.raises(exception):
            core.begin_batch(v)
        assert core.batches_started == 0 and core.pending is None
        assert not bool(core.memory.any())
    # Individually safe U but repeated accumulation outside the audited range.
    v = torch.tensor([[10**16, -(10**16), 0, 0, 0, 0]] * 2)
    for _ in range(12):
        core.begin_batch(v)
        finish(core)
    memory = core.memory.clone()
    with pytest.raises(OverflowError):
        core.begin_batch(v)
    assert torch.equal(core.memory, memory) and core.batches_started == 12
    with pytest.raises(OverflowError):
        scores_of(torch.full((1, 6), 2**53, dtype=torch.int64), torch.ones(2, 6, dtype=torch.int32))
    with pytest.raises(ValueError):
        vote_batch(torch.ones(1, 6, dtype=torch.int64), torch.tensor([2]), core.W)


def test_budget_caps_checkpoint_validation_and_snapshot_isolation():
    core = TCCRPCore("H2", 2, 6, 2)
    core.begin_batch(torch.ones(2, 6, dtype=torch.int64))
    for cap in (-2, 1, 3.0, True):
        with pytest.raises(ValueError):
            core.advance(cap)
    core.advance(2)
    with pytest.raises(ValueError):
        core.advance(0)
    saved = core.state_dict()
    restored = TCCRPCore.from_state_dict(saved)
    finish(restored)
    assert core.J == saved["J"] == 2 and restored.J == 8
    assert saved["pending"]["cursor"] == core.pending["cursor"] == 1
    for field, invalid in (("schema", "old-pilot"), ("J", 3)):
        corrupted = core.state_dict()
        corrupted[field] = invalid
        with pytest.raises(ValueError):
            TCCRPCore.from_state_dict(corrupted)
    corrupted = core.state_dict()
    corrupted["pending"]["pairs"][1, 1] = 0  # Reused coordinate.
    with pytest.raises(ValueError):
        TCCRPCore.from_state_dict(corrupted)
