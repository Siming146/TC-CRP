"""Ordered pair lists and exact mechanical quantities for the v2.1 control design.

Implements section 6/6.1/7 of ``docs/budget_tracking_v1/control_protocol_v2_1_20260920.md``.
Every rule returns an explicit ordered list of ``(plus, minus)`` index pairs, so two
independent implementations must agree pair by pair. Read-only CPU; no training,
no GPU, no new votes. Nothing here is imported by a training runner.
"""
from __future__ import annotations

import torch

Q_FIXED = 1 << 16
D_DIM = 784
K_PAIRS = 128
BASE_SEED = 20260920
N_REPEATS = 8
RULES = ("C0", "C1", "C2", "C3", "N")


def stable_order(values: torch.Tensor) -> torch.Tensor:
    """Descending stable order; ties keep the smaller index first."""
    return torch.argsort(values, descending=True, stable=True)


def j_star(m: torch.Tensor, k: int = K_PAIRS, q_scale: int = Q_FIXED):
    """Shared prefix length of the aligned chain: ``#{i : gap_i > Q}``."""
    order = stable_order(m)
    gaps = m[order[:k]] - m[torch.flip(order, dims=[0])[:k]]
    return int((gaps > q_scale).sum()), order


def pairs_c0(order: torch.Tensor, c: int, d: int = D_DIM):
    """Aligned: i-th largest with i-th smallest."""
    return [(int(order[i]), int(order[d - 1 - i])) for i in range(c)]


def pairs_c1(q_row: torch.Tensor, c: int, d: int = D_DIM):
    """Same shape as C0 but ordered by the current batch's demand q_t."""
    orderq = stable_order(q_row)
    return [(int(orderq[i]), int(orderq[d - 1 - i])) for i in range(c)]


def pairs_c2(order: torch.Tensor, c: int, d: int = D_DIM, k: int = K_PAIRS):
    """Crossed pairing; at c == k this reproduces the incumbent topk_pairs list."""
    return [(int(order[i]), int(order[d - k + i])) for i in range(c)]


def pairs_c3(order: torch.Tensor, c: int, d: int = D_DIM, k: int = K_PAIRS):
    """Reverse: the c lowest-ranked pairs inside the top-k aligned budget."""
    return [(int(order[k - c + i]), int(order[d - 1 - (k - c + i)])) for i in range(c)]


def random_seed(t: int, c: int, rep: int) -> int:
    """Pre-registered seed; independent of traversal order."""
    return BASE_SEED + 1_000_003 * t + 10_007 * c + 101 * rep


def pairs_random(c: int, seed: int, d: int = D_DIM):
    """Demand-free negative control: c pairs from 2c distinct coordinates."""
    if 2 * c > d:
        raise ValueError("Not enough coordinates for a disjoint random draw")
    generator = torch.Generator().manual_seed(int(seed))
    idx = torch.randperm(d, generator=generator)[:2 * c]
    return [(int(idx[i]), int(idx[c + i])) for i in range(c)]


def validate_pairs(pairs, c: int, d: int = D_DIM):
    """Count, index range, and disjointness of the two sides."""
    if len(pairs) != c:
        raise AssertionError(f"expected {c} pairs, got {len(pairs)}")
    plus = [p for p, _ in pairs]
    minus = [n for _, n in pairs]
    if len(set(plus)) != c or len(set(minus)) != c:
        raise AssertionError("repeated index inside one side")
    if set(plus) & set(minus):
        raise AssertionError("coordinate used as both +1 and -1")
    if any(not 0 <= x < d for x in plus + minus):
        raise AssertionError("index out of range")
    return True


def row_delta(pairs, d: int = D_DIM) -> torch.Tensor:
    """Integer zero-sum +/-1 vector; sum is exactly zero by construction."""
    delta = torch.zeros(d, dtype=torch.int64)
    for p, n in pairs:
        delta[p] += 1
        delta[n] -= 1
    if int(delta.sum()) != 0:
        raise AssertionError("row delta is not zero-sum")
    return delta


def pair_gaps(m: torch.Tensor, pairs):
    """Per-pair ``m[p] - m[n]`` in q units, in list order."""
    return torch.tensor([int(m[p]) - int(m[n]) for p, n in pairs], dtype=torch.int64)


def tracking_gain(gaps: torch.Tensor, q_scale: int = Q_FIXED) -> int:
    """``||old residual||^2 - ||new residual||^2``; positive means improvement."""
    return int(2 * q_scale * (gaps - q_scale).sum())


def tracking_gain_direct(m: torch.Tensor, pairs, q_scale: int = Q_FIXED) -> int:
    """Same quantity from the definition, used to cross-check the closed form."""
    delta = row_delta(pairs, m.numel())
    old = int((m * m).sum().item())
    new = int(((m - q_scale * delta) ** 2).sum().item())
    return old - new


def demand_projection(z: torch.Tensor, pairs) -> float:
    """Inner product of the pair list with the demand direction ``z = q/Q``."""
    return float(sum(float(z[p]) - float(z[n]) for p, n in pairs))


def direction_correct(z: torch.Tensor, pairs) -> int:
    return int(sum(1 for p, n in pairs if float(z[p]) > float(z[n])))


def vote_alignment(V: torch.Tensor, pairs) -> int:
    """Inner product of the pair list with the frozen supervised vote row."""
    return int(sum(int(V[p]) - int(V[n]) for p, n in pairs))


def pair_list_digest(pairs) -> str:
    """Stable string for comparing two implementations pair by pair."""
    return ";".join(f"{p}:{n}" for p, n in pairs)
