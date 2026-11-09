"""Isolated core for the route-B confirmation experiments (2026-09-23).

This module is new and self-contained. It does not modify the frozen cores or
the frozen P3 random-control module; it imports them read-only.

It supports three coordinate selectors and two memory modes:

* selector ``rank``: the frozen ``topk_pairs`` behaviour (descending signal,
  equal values by ascending index, bound-induced whole-pair drop, prefix
  commit). Used by the A, CUM and H2 arms so that they stay bit-comparable with
  the historical equal-J results.
* selector ``random``: one uniform permutation per active row from a dedicated
  CPU generator, matching the frozen P3 random-pairing control.
* selector ``temperature``: for an active row, with ``scale = max|g|`` and
  logits ``l_j = g_j / (tau * scale + eps)``, the k positive endpoints are
  drawn without replacement from ``softmax(l)`` and the k negative endpoints
  from ``softmax(-l)`` restricted to the remaining coordinates. Small tau
  approaches the ranked selector, large tau approaches the uniform selector.

Every batch also records proposed / kept / dropped pairs and the number of
active rows, which the route-B experiments need for the tight-bound study.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib

import torch

from snn_cuda.tc_crp_core import I64_MAX, _integer, _maxabs, _tensor, centered_demand
from snn_cuda.pairing import topk_pairs
from snn_cuda.random_pair_control_core import random_pairs

SCHEMA = "tc-crp-routeb-core-v1"
SELECTORS = ("rank", "random", "temperature")
METHOD_SELECTOR = {"A": "rank", "CUM": "rank", "H2": "rank",
                   "RAND": "random", "TAU": "temperature"}
MEMORY_METHODS = ("CUM", "H2")
DEFAULT_PAIR_SEED_OFFSET = 1000003
EPS = 1e-12


def tensor_sha(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def temperature_pairs(signal: torch.Tensor, w_row: torch.Tensor, bound: int, k: int,
                      tau: float, generator: torch.Generator):
    """Draw k positive and k negative endpoints with temperature ``tau``.

    The signal is normalised by its own maximum absolute value so that
    ``tau`` has a scale-free meaning: tau -> 0 approaches the ranked selector,
    tau -> infinity approaches the uniform selector. The returned endpoints keep
    the sampling order, and any pair whose endpoint is at the bound is dropped
    with no replacement.
    """
    if not tau > 0:
        raise ValueError("tau must be positive")
    dim = int(signal.numel())
    if k > dim // 2:
        raise ValueError("k must be <= floor(dim/2)")
    scale = float(signal.abs().max().item())
    if scale <= 0:
        scale = 1.0
    logits = signal.to(torch.float64) / (tau * scale + EPS)
    # Gumbel-top-k draws without replacement from the Plackett-Luce ranking and
    # is numerically stable, unlike a direct multinomial over extremely peaked
    # probabilities. As tau -> 0 the logit gaps dominate the Gumbel noise, so the
    # endpoints recover the ranked selector.
    uniform = torch.rand(dim, dtype=torch.float64, generator=generator).clamp_min(1e-12)
    plus = torch.topk(logits - torch.log(-torch.log(uniform)), k).indices
    neg_logits = -logits
    neg_logits[plus] = float("-inf")
    uniform = torch.rand(dim, dtype=torch.float64, generator=generator).clamp_min(1e-12)
    minus = torch.topk(neg_logits - torch.log(-torch.log(uniform)), k).indices
    ok = (w_row[plus] < bound) & (w_row[minus] > -bound)
    return plus[ok], minus[ok]


class RouteBCore:
    """Zero-initialised core with selectable coordinate rule and accounting."""

    def __init__(self, method, classes, dim, k, bound=10**9, tau=None,
                 pair_seed=None):
        if method not in METHOD_SELECTOR:
            raise ValueError("method must be one of %s" % (sorted(METHOD_SELECTOR),))
        for value, name, minimum in ((classes, "classes", 2), (dim, "dim", 2),
                                     (k, "k", 1), (bound, "bound", 1)):
            _integer(value, name, minimum)
        if k > dim // 2:
            raise ValueError("k must be <= floor(dim/2)")
        if bound > torch.iinfo(torch.int32).max or dim * bound > I64_MAX:
            raise ValueError("weight bound or row sum exceeds the storage range")
        selector = METHOD_SELECTOR[method]
        if selector in ("random", "temperature") and pair_seed is None:
            raise ValueError("stochastic selectors require an explicit pair seed")
        if selector == "temperature" and not (tau and tau > 0):
            raise ValueError("the temperature selector requires a positive tau")
        self.config = dict(method=method, selector=selector, classes=classes, dim=dim,
                           k=k, bound=bound, tau=(float(tau) if tau else None),
                           pair_seed=(int(pair_seed) if pair_seed is not None else None))
        self.W = torch.zeros(classes, dim, dtype=torch.int32)
        self.memory = None if method == "A" or method == "RAND" else torch.zeros(
            classes, dim, dtype=torch.int64)
        self.J = 0
        self.batches_started = 0
        self.pending = None
        self.stats = dict(proposed_pairs=0, kept_pairs=0, dropped_pairs=0,
                          active_row_steps=0, zero_vote_row_steps=0)
        self.generator = None
        if selector in ("random", "temperature"):
            self.generator = torch.Generator(device="cpu")
            self.generator.manual_seed(int(pair_seed))

    # ------------------------------------------------------------------ batches
    def _select(self, signal_row, w_row):
        selector = self.config["selector"]
        if selector == "rank":
            return topk_pairs(signal_row, w_row, self.config["bound"], self.config["k"])
        if selector == "random":
            return random_pairs(signal_row, w_row, self.config["bound"], self.config["k"],
                                self.generator)
        return temperature_pairs(signal_row, w_row, self.config["bound"], self.config["k"],
                                 self.config["tau"], self.generator)

    def begin_batch(self, votes):
        if self.pending is not None:
            raise RuntimeError("finish the pending batch before incorporating new votes")
        _tensor(votes, "votes", self.W.shape)
        v = votes.to(torch.int64)
        memory = self.memory
        if memory is not None:
            u = centered_demand(v)
            limit = I64_MAX // (2 * self.config["dim"])
            if _maxabs(memory) + _maxabs(u) + 1 > limit:
                raise OverflowError("memory accumulation exceeds the certified int64 range")
            memory = memory + u
        signal = v if memory is None else memory
        pairs = []
        active = (v != 0).any(1).nonzero().flatten().tolist()
        for c in active:
            plus, minus = self._select(signal[c], self.W[c])
            self.stats["proposed_pairs"] += self.config["k"]
            self.stats["kept_pairs"] += int(len(plus))
            self.stats["dropped_pairs"] += self.config["k"] - int(len(plus))
            self.stats["active_row_steps"] += 1
            pairs.extend((c, int(p), int(m)) for p, m in zip(plus.tolist(), minus.tolist()))
        self.stats["zero_vote_row_steps"] += self.config["classes"] - len(active)
        self.memory = memory
        self.batches_started += 1
        self.pending = dict(pairs=torch.tensor(pairs, dtype=torch.int64), cursor=0) if pairs else None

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
        if bool(((before_p >= self.config["bound"])
                 | (before_m <= -self.config["bound"])).any()):
            raise RuntimeError("pending pair invalidated by external state modification")
        self.W[c, p] += 1
        self.W[c, m] -= 1
        dp = self.W[c, p].to(torch.int64) - before_p.to(torch.int64)
        dm = self.W[c, m].to(torch.int64) - before_m.to(torch.int64)
        if self.config["method"] == "H2":
            self.memory[c, p] -= dp
            self.memory[c, m] -= dm
        spent = int(dp.abs().sum() + dm.abs().sum())
        self.J += spent
        self.pending["cursor"] = stop
        if stop == len(pairs):
            self.pending = None
        return spent

    # -------------------------------------------------------------------- state
    def state_dict(self):
        return deepcopy(dict(schema=SCHEMA, config=self.config, W=self.W,
                             memory=self.memory, J=self.J,
                             batches_started=self.batches_started, pending=self.pending,
                             stats=self.stats,
                             rng=(self.generator.get_state() if self.generator is not None else None)))

    @classmethod
    def from_state_dict(cls, state):
        s = deepcopy(state)
        if s.get("schema") != SCHEMA:
            raise ValueError("unsupported checkpoint schema")
        config = {k: v for k, v in s["config"].items() if k != "selector"}
        core = cls(**config)
        core.W = s["W"]
        core.memory = s["memory"]
        core.J, core.batches_started = s["J"], s["batches_started"]
        core.pending, core.stats = s["pending"], s["stats"]
        if core.generator is not None and s["rng"] is not None:
            core.generator.set_state(s["rng"])
        core.check_invariants()
        return core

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
        if self.memory is not None:
            _tensor(self.memory, "memory", shape)
            if (self.memory.dtype != torch.int64
                    or _maxabs(self.memory) > I64_MAX // (2 * shape[1])
                    or bool((self.memory.sum(1) != 0).any())):
                raise ValueError("invalid memory range, dtype, or row sum")
        if self.scheduler_mismatch(shape):
            raise ValueError("pending endpoints must be disjoint and in class order")

    def scheduler_mismatch(self, shape):
        if self.pending is None:
            return False
        pairs, cursor = self.pending["pairs"], self.pending["cursor"]
        if pairs.dtype != torch.int64 or pairs.ndim != 2 or pairs.shape[1] != 3:
            return True
        if not 0 <= cursor < len(pairs):
            return True
        c, p, m = pairs.t()
        if (int(c.min()) < 0 or int(c.max()) >= shape[0]
                or int(p.min()) < 0 or int(m.min()) < 0
                or int(p.max()) >= shape[1] or int(m.max()) >= shape[1]):
            return True
        endpoints = torch.cat((c * shape[1] + p, c * shape[1] + m))
        if (endpoints.unique().numel() != endpoints.numel()
                or int(torch.bincount(c).max()) > self.config["k"]
                or bool((c[1:] < c[:-1]).any())):
            return True
        c2, p2, m2 = pairs[cursor:].t()
        return bool(((self.W[c2, p2] >= self.config["bound"])
                     | (self.W[c2, m2] <= -self.config["bound"])).any())


def advance_to_next_point(core, order_generator, x, y, config, state, vote_function,
                          clock=None):
    """Drive one route-B run to the next unfilled budget point (see P3 core)."""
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
