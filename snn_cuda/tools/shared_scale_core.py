"""Isolated CPU demand prototype; not imported by any training runner.

Balanced remainder rounding follows budget_tracking.calibrate_q, with a
shared denominator. This is an adaptation, not a new rounding algorithm.
"""
import torch

Q_FIXED = 65536
MAX_INT = torch.iinfo(torch.int64).max


def row_denominators(u, k=128, Q=Q_FIXED):
    if u.device.type != "cpu" or u.dtype != torch.int64 or u.ndim != 2:
        raise ValueError("Expected a CPU int64 matrix")
    if not u.shape[0] or not 1 <= k <= u.shape[1] // 2 or Q < 1:
        raise ValueError("Invalid dimensions, k, or Q")
    # Conservative bound protects abs, reductions, Q*k*m and Q*k*abs(u).
    limit = MAX_INT // (Q * k * u.shape[1])
    if int(u.min()) < -limit or int(u.max()) > limit:
        raise OverflowError("Demand exceeds audited int64 range")
    if u.sum(1).ne(0).any():
        raise ValueError("Demand rows must have zero sum")
    return torch.maximum(k * u.abs().max(1).values, u.clamp(min=0).sum(1))


def reference_from_prefix(prefix, k=128, Q=Q_FIXED):
    if prefix.ndim != 3 or not len(prefix):
        raise ValueError("Expected a nonempty demand prefix")
    return max(1, max(int(row_denominators(u, k, Q).max()) for u in prefix))


def round_with_denominator(u, denominator, k=128, Q=Q_FIXED):
    denominators = row_denominators(u, k, Q)
    if not isinstance(denominator, int) or not 1 <= denominator <= MAX_INT:
        raise ValueError("Denominator must be a positive int64 integer")
    if denominator < int(denominators.max()):
        raise ValueError("Denominator violates the demand capacity")
    result = torch.zeros_like(u)
    for c, row in enumerate(u):
        numerator = Q * k * row.abs()
        base = numerator // denominator
        remainder = numerator % denominator
        mass = int(row.clamp(min=0).sum())
        target = Q * k * mass // denominator
        for sign in (1, -1):
            indices = (row * sign > 0).nonzero().flatten()
            needed = target - int(base[indices].sum())
            if not 0 <= needed <= len(indices):
                raise ArithmeticError("Invalid balanced rounding mass")
            order = torch.argsort(remainder[indices], descending=True, stable=True)
            base[indices[order[:needed]]] += 1
        result[c] = base * torch.sign(row)
    return result


def calibrate_fixed_shared(u, reference, k=128, Q=Q_FIXED):
    if not isinstance(reference, int) or not 1 <= reference <= MAX_INT:
        raise ValueError("Reference must be a positive int64 integer")
    denominator = max(reference, int(row_denominators(u, k, Q).max()))
    return round_with_denominator(u, denominator, k, Q), denominator
