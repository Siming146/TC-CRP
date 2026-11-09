"""Isolated adaptive-quota operator; not imported by any training runner.

Keep only the leading top-k / bottom-k pairs whose gap exceeds one unit step.
With ``m`` in fixed-point demand units (``q`` units, denominator ``Q``), a pair
changes the squared residual by ``2Q(Q - gap)``, so a pair lowers the residual
exactly when ``gap > Q``. Dropping the rest is the exact minimiser of
``||m - Q*delta||^2`` over the at-most-k action set

    A_{<=k} = {delta in {-1,0,1}^d : sum(delta) = 0, ||delta||_0 <= 2k}

whenever the weight bound does not bind, ``k <= d/2``, and gaps are ordered
non-increasing (hence the kept pairs form a prefix). It reduces to the
non-increasing (hence the kept pairs form a prefix). When the bound does not
bind and all k gaps exceed ``Q`` it performs the same update as
:func:`snn_cuda.pairing.topk_pairs`: the +1 set and the -1 set coincide, though
this module lists the tails in aligned order (i-th largest with i-th smallest)
while the incumbent lists them in crossed order; the index arrays differ while
the applied update on ``W`` does not. The gap decomposition needs the aligned
order, so the two rules are one action set under two index orderings. The name
A-ada is an experiment label, not a confirmed algorithm name, and this module
must not be wired into a runner without approval.
"""
from __future__ import annotations

import torch

Q_FIXED = 1 << 16


def ordered_tails(m: torch.Tensor, k: int):
    """i-th largest and i-th smallest coordinates, paired in the same order."""
    if m.ndim != 1 or not 1 <= k <= m.numel() // 2:
        raise ValueError("Expected a 1-D row with 1 <= k <= d/2")
    order = torch.argsort(m, descending=True, stable=True)
    return order[:k], torch.flip(order, dims=[0])[:k]


def pair_gaps(m: torch.Tensor, k: int) -> torch.Tensor:
    """``gap_i = m_(i) - m_(d+1-i)``; non-increasing in ``i``."""
    plus, minus = ordered_tails(m, k)
    return m[plus] - m[minus]


def kept_pairs(m: torch.Tensor, k: int, q_scale: int = Q_FIXED) -> int:
    """Number of leading pairs that strictly lower the tracking residual."""
    return int((pair_gaps(m, k) > q_scale).sum())


def adaptive_pairs(vote_row: torch.Tensor, w_row: torch.Tensor, bound: int, k: int,
                   q_scale: int = Q_FIXED):
    """Return ``(plus_idx, minus_idx)``, at most ``k`` pairs, possibly empty.

    Bound-dropped pairs are discarded rather than replaced by lower-gap ones,
    matching the incumbent rule's semantics and keeping every kept pair
    residual-reducing.
    """
    plus, minus = ordered_tails(vote_row, k)
    j = kept_pairs(vote_row, k, q_scale)          # gaps are non-increasing ⇒ prefix
    plus, minus = plus[:j], minus[:j]
    ok = (w_row[plus] < bound) & (w_row[minus] > -bound)
    plus, minus = plus[ok], minus[ok]
    keep = plus != minus
    return plus[keep], minus[keep]
