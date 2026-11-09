"""Resumable fixed-pair execution for BT3; no datasets, CUDA, or I/O here.

W/memory remain on CPU to preserve the reference integer/sorting semantics.
The caller may compute frozen batch votes and validation scores on CUDA.
"""
from __future__ import annotations

import torch

from snn_cuda.budget_tracking import Q_FIXED, calibrate_q_batch
from snn_cuda.experiments.run_publication_v22 import h1_update_from_V
from snn_cuda.pairing import apply_pairs, topk_pairs

METHODS = ("H2", "S-CUM", "S-H2")


def initial_state(method, rows=10, dim=784, k=128, bound=10**9):
    if method not in METHODS or not 1 <= k <= dim // 2:
        raise ValueError("Invalid method or fixed pair quota")
    return {
        "method": method, "k": k, "bound": bound,
        "W": torch.zeros(rows, dim, dtype=torch.int32),
        "memory": torch.zeros(rows, dim, dtype=torch.int64),
        "seen": torch.zeros(rows, dim, dtype=torch.int64),
        "pending": None, "J": 0, "batches": 0, "active_rows": 0,
        "dropped_pairs": 0, "q_vs_V_order_diff": 0,
        "U_l1_sum": 0, "q_l1_sum": 0, "U_max": 0,
        "identity_max_error": 0,
    }


def begin_batch(state, V):
    """Freeze V and q once. No demand is accumulated again on resume."""
    if state["pending"] is not None:
        raise RuntimeError("Previous batch has uncommitted actions")
    V = V.detach().cpu().to(torch.int64).clone()
    if V.shape != state["W"].shape:
        raise ValueError("Vote shape mismatch")
    # Real inputs are 128 samples of features in [0,1024]. Conservative
    # coordinate bound prevents d*V, sum(V), Q*k*abs(U) from overflowing.
    vmax = int(V.abs().max())
    dim = V.shape[1]
    if vmax > torch.iinfo(torch.int64).max // (4 * dim * Q_FIXED * state["k"]):
        raise OverflowError("Vote outside audited integer range")
    U = h1_update_from_V(V)
    q = calibrate_q_batch(U, state["k"])
    if (bool(q.sum(1).ne(0).any()) or int(q.abs().max()) > Q_FIXED
            or bool((q.abs().sum(1) > 2 * state["k"] * Q_FIXED).any())):
        raise ArithmeticError("Infeasible calibrated demand")
    state["pending"] = {
        "V": V, "U": U, "q": q,
        "active": V.ne(0).any(1).nonzero().flatten().tolist(),
        "row_cursor": 0, "pairs": None, "pair_cursor": 0,
    }
    state["batches"] += 1


def _prepare_row(state):
    p = state["pending"]
    c = p["active"][p["row_cursor"]]
    demand = p["U"][c] if state["method"] == "H2" else p["q"][c]
    limit = torch.iinfo(torch.int64).max // 4
    if max(int(state["memory"][c].abs().max()),
           int(state["seen"][c].abs().max())) > limit:
        raise OverflowError("Accumulated demand outside audited range")
    state["memory"][c] += demand
    state["seen"][c] += demand
    state["active_rows"] += 1
    state["U_l1_sum"] += int(p["U"][c].abs().sum())
    state["q_l1_sum"] += int(p["q"][c].abs().sum())
    state["U_max"] = max(state["U_max"], int(p["U"][c].abs().max()))
    args = (state["W"][c], state["bound"], state["k"])
    plus, minus = topk_pairs(state["memory"][c], *args)
    pq, mq = topk_pairs(p["q"][c], *args)
    pv, mv = topk_pairs(p["V"][c], *args)
    state["q_vs_V_order_diff"] += int(not (
        torch.equal(pq, pv) and torch.equal(mq, mv)))
    # k <= d/2 gives disjoint stable-sort ends, even for constant demand.
    state["dropped_pairs"] += state["k"] - plus.numel()
    p["pairs"] = (plus, minus)
    p["pair_cursor"] = 0


def commit(state, max_pairs):
    """Commit at most max_pairs complete pairs, in one current row.

    Callers bound this by the next exact J checkpoint. A zero return may
    simply finish a zero-action row or batch, and is not a training failure.
    """
    if max_pairs < 1:
        raise ValueError("Positive commit allowance required")
    p = state["pending"]
    if p is None:
        return 0
    if p["row_cursor"] == len(p["active"]):
        state["pending"] = None
        return 0
    if p["pairs"] is None:
        _prepare_row(state)
    c = p["active"][p["row_cursor"]]
    plus, minus = p["pairs"]
    lo = p["pair_cursor"]
    hi = min(lo + max_pairs, plus.numel())
    before = state["W"][c].clone()
    n = apply_pairs(state["W"][c], plus[lo:hi], minus[lo:hi], state["bound"])
    delta = state["W"][c].to(torch.int64) - before.to(torch.int64)
    if n != hi - lo or int(delta.abs().sum()) != 2 * n:
        raise ArithmeticError("Frozen legal pair accounting changed")
    if state["method"] != "S-CUM":
        scale = 1 if state["method"] == "H2" else Q_FIXED
        state["memory"][c] -= scale * delta
    state["J"] += 2 * n
    p["pair_cursor"] = hi
    if hi == plus.numel():
        p["row_cursor"] += 1
        p["pairs"] = None
        p["pair_cursor"] = 0
        if p["row_cursor"] == len(p["active"]):
            state["pending"] = None
    check_identity(state)
    return n


def check_identity(state):
    expected = state["seen"]
    if state["method"] != "S-CUM":
        scale = 1 if state["method"] == "H2" else Q_FIXED
        expected = expected - scale * state["W"].to(torch.int64)
    error = int((expected - state["memory"]).abs().max())
    state["identity_max_error"] = max(error, state["identity_max_error"])
    if error or bool(state["W"].to(torch.int64).sum(1).ne(0).any()):
        raise ArithmeticError("Exact memory/zero-sum invariant failed")
    if int(state["W"].abs().max()) > state["bound"]:
        raise ArithmeticError("Weight bound failed")


def diagnostics(state):
    check_identity(state)
    n = state["active_rows"]
    scale = 1 if state["method"] == "H2" else Q_FIXED
    residual = state["seen"].double() / scale - state["W"].double()
    return {
        "J": state["J"], "batches": state["batches"], "active_rows": n,
        "dropped_pairs": state["dropped_pairs"],
        "q_vs_V_order_diff": state["q_vs_V_order_diff"],
        "mean_absolute_U_capacity": state["U_l1_sum"] / max(1, 2 * state["k"] * n),
        "mean_absolute_q_capacity": state["q_l1_sum"] / max(1, 2 * state["k"] * Q_FIXED * n),
        "net_demand_capacity": float(state["seen"].double().abs().sum()) / max(1, 2 * state["k"] * scale * n),
        "tracking_frobenius": float(residual.norm()),
        "identity_max_error": state["identity_max_error"],
        "rowsum_max_abs": int(state["W"].to(torch.int64).sum(1).abs().max()),
        "weight_max_abs": int(state["W"].abs().max()),
        "memory_max_abs": int(state["memory"].abs().max()),
        "memory_l1": int(state["memory"].abs().sum()),
        "memory_bytes": state["memory"].numel() * state["memory"].element_size(),
        "partial_batch": state["pending"] is not None,
        "full_step_theorem_not_asserted": True,
    }
