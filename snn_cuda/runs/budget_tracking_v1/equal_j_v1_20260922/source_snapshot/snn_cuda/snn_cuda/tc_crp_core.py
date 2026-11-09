"""Frozen A/CUM/H2 CPU reference and resumable pair-budget adapter.

No datasets, encoding changes, training loop, or CUDA calls. Complete batches
preserve publication_v22/v23 semantics. A budget endpoint is a deterministic
prefix of those actions, not a new optimum for the shortened quota.
"""
from __future__ import annotations

from copy import deepcopy

import torch

from snn_cuda.pairing import topk_pairs

METHODS = ("A", "CUM", "H2")
SCHEMA = "tc-crp-core-v1"
I64_MAX = torch.iinfo(torch.int64).max
INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _tensor(value, name, shape=None):
    if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
        raise ValueError(f"{name} must be a CPU tensor")
    if value.dtype not in INTEGER_DTYPES:
        raise ValueError(f"{name} must have integer dtype")
    if shape is not None and tuple(value.shape) != tuple(shape):
        raise ValueError(f"{name} has incorrect shape")


def _maxabs(value):
    # Python integers avoid abs(INT64_MIN) wrapping before the range check.
    return max(abs(int(value.min())), abs(int(value.max()))) if value.numel() else 0


def centered_demand(votes):
    _tensor(votes, "votes")
    if votes.ndim != 2 or votes.shape[1] < 2:
        raise ValueError("votes must be a matrix with at least two coordinates")
    d = votes.shape[1]
    if 2 * d * _maxabs(votes) > I64_MAX:
        raise OverflowError("d*V - sum(V) cannot be certified safe in int64")
    v = votes.to(torch.int64)
    return d * v - v.sum(1, keepdim=True)


def scores_of(features, weights):
    """Legacy float64 scores, restricted to exactly representable integer sums."""
    _tensor(features, "features")
    _tensor(weights, "weights")
    if (features.ndim != 2 or weights.ndim != 2 or weights.shape[0] < 2
            or features.shape[1] != weights.shape[1] or weights.shape[1] < 2):
        raise ValueError("incompatible feature/weight matrices")
    if (max(_maxabs(features), _maxabs(weights)) > 2**53
            or weights.shape[1] * _maxabs(features) * _maxabs(weights) > 2**53):
        raise OverflowError("integer dot products are not certified exact in float64")
    return features.to(torch.float64) @ weights.to(torch.float64).t()


def unique_predictions(features, weights):
    """Return -1 for a tied maximum; ties are incorrect for every valid label."""
    scores = scores_of(features, weights)
    values, predictions = scores.max(1)
    unique = (scores == values[:, None]).sum(1) == 1
    return torch.where(unique, predictions, -1)


def vote_batch(features, labels, weights):
    """Frozen-W class-discriminative votes, margin=1, smallest-index rival ties."""
    scores = scores_of(features, weights)
    _tensor(labels, "labels", (features.shape[0],))
    y = labels.to(torch.int64)
    if y.numel() and (int(y.min()) < 0 or int(y.max()) >= weights.shape[0]):
        raise ValueError("labels are outside the configured class range")
    if features.shape[0] * _maxabs(features) > I64_MAX:
        raise OverflowError("vote accumulation cannot be certified safe in int64")
    sy = scores.gather(1, y[:, None]).squeeze(1)
    scores.scatter_(1, y[:, None], float("-inf"))
    rival_score, rival = scores.max(1)
    bad = sy <= rival_score
    votes = torch.zeros_like(weights, dtype=torch.int64)
    selected = features[bad].to(torch.int64)
    votes.index_add_(0, y[bad], selected)
    votes.index_add_(0, rival[bad], -selected)
    return votes, rival, bad


class TCCRPCore:
    """A zero-initialized CPU core. Call begin_batch once, then advance as needed.

    ``advance(target_j)`` uses an absolute even cap on cumulative coordinate
    writes. It may return below the cap when this batch has no more actions.
    The caller owns data order, its cursor/RNG, and any outer training limit.
    Do not modify W, memory, or pending while a batch is being committed.
    """

    def __init__(self, method, classes, dim, k, bound=10**9):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        for value, name, minimum in ((classes, "classes", 2), (dim, "dim", 2),
                                     (k, "k", 1), (bound, "bound", 1)):
            _integer(value, name, minimum)
        if k > dim // 2:
            raise ValueError("k must be <= floor(dim/2)")
        if bound > torch.iinfo(torch.int32).max or dim * bound > I64_MAX:
            raise ValueError("weight bound or row sum exceeds the storage range")
        self.config = dict(method=method, classes=classes, dim=dim, k=k, bound=bound)
        self.W = torch.zeros(classes, dim, dtype=torch.int32)
        self.memory = None if method == "A" else torch.zeros(classes, dim, dtype=torch.int64)
        self.J = 0
        self.batches_started = 0
        self.pending = None

    def begin_batch(self, votes):
        if self.pending is not None:
            raise RuntimeError("finish the pending batch before incorporating new votes")
        _tensor(votes, "votes", self.W.shape)
        v = votes.to(torch.int64)
        memory = self.memory
        if memory is not None:
            u = centered_demand(v)
            # Keep headroom for the actual +/-1 subtraction and row-sum audits.
            limit = I64_MAX // (2 * self.config["dim"])
            if _maxabs(memory) + _maxabs(u) + 1 > limit:
                raise OverflowError("memory accumulation exceeds the certified int64 range")
            memory = memory + u
        signal = v if memory is None else memory
        pairs = []
        for c in (v != 0).any(1).nonzero().flatten().tolist():
            plus, minus = topk_pairs(signal[c], self.W[c], self.config["bound"], self.config["k"])
            pairs.extend((c, p, m) for p, m in zip(plus.tolist(), minus.tolist()))
        # Commit incorporation only after every validation and selection succeeds.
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
        if bool(((before_p >= self.config["bound"]) | (before_m <= -self.config["bound"])).any()):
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

    def state_dict(self):
        """Copy model + pending actions; no aliasing with the live core."""
        return deepcopy(dict(schema=SCHEMA, config=self.config, W=self.W,
                             memory=self.memory, J=self.J,
                             batches_started=self.batches_started, pending=self.pending))

    @classmethod
    def from_state_dict(cls, state):
        """Restore this schema only; never reinterpret partially committed pilots."""
        s = deepcopy(state)
        if s.get("schema") != SCHEMA:
            raise ValueError("unsupported checkpoint schema")
        core = cls(**s["config"])
        core.W, core.memory = s["W"], s["memory"]
        core.J, core.batches_started, core.pending = s["J"], s["batches_started"], s["pending"]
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
        if self.config["method"] == "A":
            if self.memory is not None:
                raise ValueError("A must not have historical memory")
        else:
            _tensor(self.memory, "memory", shape)
            if (self.memory.dtype != torch.int64
                    or _maxabs(self.memory) > I64_MAX // (2 * shape[1])
                    or bool((self.memory.sum(1) != 0).any())):
                raise ValueError("invalid memory range, dtype, or row sum")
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
            c, p, m = pairs[cursor:].t()
            if bool(((self.W[c, p] >= self.config["bound"]) | (self.W[c, m] <= -self.config["bound"])).any()):
                raise ValueError("pending pair would violate the weight bound")
