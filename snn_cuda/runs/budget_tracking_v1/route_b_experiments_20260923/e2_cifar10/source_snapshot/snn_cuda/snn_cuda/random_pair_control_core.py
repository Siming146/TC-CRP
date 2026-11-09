"""Isolated random-pairing control core for the P3 ablation (RAND arm).

The RAND arm keeps everything of the frozen A arm except the coordinate
selector: inside a batch W is frozen, votes are the same class-discriminative
integer votes, the same V != 0 gating applies, and each committed pair still
costs two unit actions under the same weight bound and cumulative budget.
Only the choice of coordinates is random.

Definition (gpt_plan.md V2.6 section 6.2): for every class row with ``V_c != 0``,
in ascending class order, draw one uniform random permutation ``rho`` of length
``d`` from a dedicated CPU ``torch.Generator`` and use

    (p_l, n_l) = (rho[l], rho[d - k + l]),  l = 0, ..., k - 1.

Every pair applies ``+e_p - e_n``. If either endpoint would leave the bound the
whole pair is dropped: no replacement, no resampling, no reordering. Pairs are
committed as a prefix of the class-then-index sequence, two unit actions per
pair. There is no memory, and the vote values never influence the choice.

This module is deliberately separate from ``tc_crp_core``: it imports the frozen
helpers read-only and does not modify the frozen core, the old runners, or any
historical output path.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib

import torch

from snn_cuda.tc_crp_core import I64_MAX, _integer, _maxabs, _tensor

SCHEMA = "tc-crp-random-core-v1"
METHOD = "RAND"
PAIR_SEED_OFFSET = 1000003


def pair_seed_for(run_seed: int) -> int:
    """The dedicated pairing seed of one run: 1000003 + run seed."""
    _integer(run_seed, "run_seed")
    return PAIR_SEED_OFFSET + run_seed


def tensor_sha(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def random_pairs(vote_row: torch.Tensor, w_row: torch.Tensor, bound: int, k: int,
                 generator: torch.Generator):
    """One class row: consume exactly one permutation and return legal pairs.

    Returned indices keep the permutation order and drop any pair whose endpoint
    is already at the bound. Nothing is drawn again to replace a dropped pair.
    """
    dim = int(vote_row.numel())
    if k > dim // 2:
        raise ValueError("k must be <= floor(dim/2)")
    order = torch.randperm(dim, generator=generator)
    plus, minus = order[:k], order[dim - k:]
    ok = (w_row[plus] < bound) & (w_row[minus] > -bound)
    return plus[ok], minus[ok]


class RandomPairCore:
    """Zero-initialized RAND core. One ``begin_batch`` then any number of ``advance``.

    ``state_dict`` carries the dedicated pairing RNG state, so a restored run
    continues the same random stream instead of drawing new permutations.
    """

    def __init__(self, classes, dim, k, bound=10**9, pair_seed=None):
        if pair_seed is None:
            raise ValueError("RAND requires an explicit dedicated pair seed")
        for value, name, minimum in ((classes, "classes", 2), (dim, "dim", 2),
                                     (k, "k", 1), (bound, "bound", 1)):
            _integer(value, name, minimum)
        if k > dim // 2:
            raise ValueError("k must be <= floor(dim/2)")
        if bound > torch.iinfo(torch.int32).max or dim * bound > I64_MAX:
            raise ValueError("weight bound or row sum exceeds the storage range")
        _integer(pair_seed, "pair_seed")
        self.config = dict(method=METHOD, classes=classes, dim=dim, k=k, bound=bound,
                           pair_seed=int(pair_seed))
        self.W = torch.zeros(classes, dim, dtype=torch.int32)
        self.J = 0
        self.batches_started = 0
        self.pending = None
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(pair_seed))

    # ------------------------------------------------------------------ batches
    def begin_batch(self, votes):
        if self.pending is not None:
            raise RuntimeError("finish the pending batch before incorporating new votes")
        _tensor(votes, "votes", self.W.shape)
        v = votes.to(torch.int64)
        pairs = []
        for c in (v != 0).any(1).nonzero().flatten().tolist():
            # V = 0 rows draw nothing; a nonzero constant V row still acts.
            plus, minus = random_pairs(v[c], self.W[c], self.config["bound"],
                                       self.config["k"], self.generator)
            pairs.extend((c, int(p), int(m)) for p, m in zip(plus.tolist(), minus.tolist()))
        self.batches_started += 1
        if pairs:
            self.pending = dict(pairs=torch.tensor(pairs, dtype=torch.int64), cursor=0)
        else:
            self.pending = None

    def advance(self, target_j):
        _integer(target_j, "target_j")
        if target_j % 2 or target_j < self.J:
            raise ValueError("target_j must be even and >= the current J")
        if self.pending is None or target_j == self.J:
            return 0
        cursor = self.pending["cursor"]
        pairs = self.pending["pairs"]
        stop = min(len(pairs), cursor + (target_j - self.J) // 2)
        c, p, m = pairs[cursor:stop].t()
        before_p, before_m = self.W[c, p].clone(), self.W[c, m].clone()
        if bool(((before_p >= self.config["bound"]) | (before_m <= -self.config["bound"])).any()):
            raise RuntimeError("pending pair invalidated by external state modification")
        self.W[c, p] += 1
        self.W[c, m] -= 1
        dp = self.W[c, p].to(torch.int64) - before_p.to(torch.int64)
        dm = self.W[c, m].to(torch.int64) - before_m.to(torch.int64)
        spent = int(dp.abs().sum() + dm.abs().sum())
        self.J += spent
        self.pending["cursor"] = stop
        if stop == len(pairs):
            self.pending = None
        return spent

    # -------------------------------------------------------------------- state
    def state_dict(self):
        return deepcopy(dict(schema=SCHEMA, config=self.config, W=self.W, J=self.J,
                             batches_started=self.batches_started, pending=self.pending,
                             rng=self.generator.get_state()))

    @classmethod
    def from_state_dict(cls, state):
        s = deepcopy(state)
        if s.get("schema") != SCHEMA:
            raise ValueError("unsupported checkpoint schema")
        config = {k: v for k, v in s["config"].items() if k != "method"}
        core = cls(**config)
        core.W = s["W"]
        core.J, core.batches_started, core.pending = s["J"], s["batches_started"], s["pending"]
        core.generator.set_state(s["rng"])
        core.check_invariants()
        return core

    def pair_rng_sha(self) -> str:
        return hashlib.sha256(self.generator.get_state().numpy().tobytes()).hexdigest()

    def check_invariants(self):
        shape = (self.config["classes"], self.config["dim"])
        _tensor(self.W, "W", shape)
        if self.W.dtype != torch.int32 or _maxabs(self.W) > self.config["bound"]:
            raise ValueError("invalid weight dtype or bound")
        if bool((self.W.to(torch.int64).sum(1) != 0).any()):
            raise ValueError("weight row sums must be zero")
        _integer(self.J, "J")
        _integer(self.batches_started, "batches_started")
        if self.J % 2 or self.J > 2 * self.config["k"] * shape[0] * self.batches_started:
            raise ValueError("invalid cumulative action count")
        if self.pending is not None:
            pairs, cursor = self.pending["pairs"], self.pending["cursor"]
            _tensor(pairs, "pairs")
            _integer(cursor, "cursor")
            if pairs.dtype != torch.int64 or pairs.ndim != 2 or pairs.shape[1] != 3:
                raise ValueError("invalid pending pair shape or dtype")
            if not 0 <= cursor < len(pairs) or self.batches_started == 0 or 2 * cursor > self.J:
                raise ValueError("invalid pending cursor")
            c, p, m = pairs.t()
            if (int(c.min()) < 0 or int(c.max()) >= shape[0]
                    or int(p.min()) < 0 or int(m.min()) < 0
                    or int(p.max()) >= shape[1] or int(m.max()) >= shape[1]):
                raise ValueError("pending coordinate outside shape")
            endpoints = torch.cat((c * shape[1] + p, c * shape[1] + m))
            if (endpoints.unique().numel() != endpoints.numel()
                    or int(torch.bincount(c).max()) > self.config["k"]
                    or bool((c[1:] < c[:-1]).any())):
                raise ValueError("pending endpoints must be disjoint and in class order")
            c2, p2, m2 = pairs[cursor:].t()
            if bool(((self.W[c2, p2] >= self.config["bound"])
                     | (self.W[c2, m2] <= -self.config["bound"])).any()):
                raise ValueError("pending pair would violate the weight bound")


def advance_to_next_point(core, order_generator, x, y, config, state, vote_function,
                          clock=None):
    """Drive one RAND stream until the next unfilled budget point is reached.

    ``state`` carries the data-order stream (epoch, cursor, perm, samples_seen,
    order_hashes, metrics, vote_calls) and is mutated in place. The caller owns
    checkpointing and evaluation; this function only advances training.

    Returns ``(status, state)`` with status in ``checkpoint`` (J equals the next
    point), ``complete`` (all points filled), ``not_reached`` (epoch limit) or
    ``wallclock_stop`` (deadline minus reserve reached).
    """
    import time as _time
    clock = clock or _time.time
    if len(state["metrics"]) >= len(config["points"]):
        return "complete", state
    target = config["points"][len(state["metrics"])]
    deadline = config.get("deadline")
    reserve = config.get("reserve_seconds", 30)
    while True:
        if core.J > target:
            raise ArithmeticError("Missed exact J checkpoint")
        if core.J == target:
            return "checkpoint", state
        if deadline is not None and clock() >= deadline - reserve:
            return "wallclock_stop", state
        if core.pending is None:
            if state["perm"] is None or state["cursor"] == len(y):
                if state["epoch"] >= config["epochs_max"]:
                    return "not_reached", state
                state["perm"] = torch.randperm(len(y), generator=order_generator)
                state["order_hashes"].append(tensor_sha(state["perm"]))
                state["epoch"] += 1
                state["cursor"] = 0
            idx = state["perm"][state["cursor"]:state["cursor"] + config["batch"]]
            votes = vote_function(x[idx], y[idx], core.W)
            core.begin_batch(votes)
            state["vote_calls"] += 1
            state["cursor"] += len(idx)
            state["samples_seen"] += len(idx)
        core.advance(target)
