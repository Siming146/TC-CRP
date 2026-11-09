"""Isolated S-H2-ada engine: S-H2 with an adaptive pair quota.

Only one thing differs from :mod:`snn_cuda.budget_tracking_pilot`: the per-row
action keeps the leading top-k/bottom-k pairs whose gap exceeds one unit step
instead of always keeping k. Memory, subtraction, accounting, zero-sum and
bound semantics are unchanged, so ``method = "S-H2-ada"`` satisfies every
``!= "S-CUM"`` / ``== "H2"`` branch in the incumbent engine with the same
meaning as S-H2. Nothing here is imported by an existing runner or shared
module; the incumbent modules are untouched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS) not in sys.path:      # single source: the tested isolated operator
    sys.path.insert(0, str(_TOOLS))

from snn_cuda import budget_tracking_pilot as pilot  # noqa: E402
from snn_cuda.budget_tracking import Q_FIXED, calibrate_q_batch  # noqa: E402
from snn_cuda.experiments.run_publication_v22 import h1_update_from_V  # noqa: E402
from snn_cuda.pairing import apply_pairs, topk_pairs  # noqa: E402
from adaptive_quota_core import adaptive_pairs  # noqa: E402

METHODS = ("S-H2-ada",)
FULL_STEP_REFERENCE = "S-H2"

#: Keys the incumbent engine does not carry; accumulated per active row.
ADAPTIVE_KEYS = ("kept_pairs", "proposed_pairs", "rows_kept_zero", "rows_full_quota")


def initial_state(method, rows=10, dim=784, k=128, bound=10**9):
    if method not in METHODS or not 1 <= k <= dim // 2:
        raise ValueError("Invalid method or fixed pair quota")
    state = pilot.initial_state(FULL_STEP_REFERENCE, rows, dim, k, bound)
    state["method"] = method
    state.update({key: 0 for key in ADAPTIVE_KEYS})
    return state


begin_batch = pilot.begin_batch          # method-agnostic
check_identity = pilot.check_identity    # method-agnostic for non-CUM/H2 labels


def prepare_row(state):
    """Incumbent row preparation with the adaptive quota in place of P_k."""
    p = state["pending"]
    c = p["active"][p["row_cursor"]]
    demand = p["q"][c]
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
    plus, minus = adaptive_pairs(state["memory"][c], *args)
    pq, mq = topk_pairs(p["q"][c], *args)
    pv, mv = topk_pairs(p["V"][c], *args)
    state["q_vs_V_order_diff"] += int(not (
        torch.equal(pq, pv) and torch.equal(mq, mv)))
    state["dropped_pairs"] += state["k"] - plus.numel()
    state["kept_pairs"] += int(plus.numel())
    state["proposed_pairs"] += state["k"]
    state["rows_kept_zero"] += int(plus.numel() == 0)
    state["rows_full_quota"] += int(plus.numel() == state["k"])
    p["pairs"] = (plus, minus)
    p["pair_cursor"] = 0


def commit(state, max_pairs):
    """Commit at most ``max_pairs`` complete pairs; same accounting as the incumbent."""
    if max_pairs < 1:
        raise ValueError("Positive commit allowance required")
    p = state["pending"]
    if p is None:
        return 0
    if p["row_cursor"] == len(p["active"]):
        state["pending"] = None
        return 0
    if p["pairs"] is None:
        prepare_row(state)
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


def diagnostics(state):
    base = pilot.diagnostics(state)
    active = state["active_rows"]
    base.update({
        "kept_pairs": state["kept_pairs"],
        "proposed_pairs": state["proposed_pairs"],
        "kept_pair_ratio": state["kept_pairs"] / max(1, state["proposed_pairs"]),
        "rows_kept_zero": state["rows_kept_zero"],
        "rows_full_quota": state["rows_full_quota"],
        "rows_full_quota_ratio": state["rows_full_quota"] / max(1, active),
    })
    return base


def apply_S_adaptive(method, W, mem, V, k, bound, Q=Q_FIXED):
    """Row-at-a-time reference for the sanity comparison; mirrors the engine."""
    if method not in METHODS:
        raise ValueError(method)
    U = h1_update_from_V(V)
    q = calibrate_q_batch(U, k, Q)
    active = (V != 0).any(dim=1).nonzero(as_tuple=False).view(-1).tolist()
    budget = {key: 0 for key in ADAPTIVE_KEYS}
    for c in active:
        mem[c].copy_(mem[c] + q[c])
        before = W[c].clone()
        plus, minus = adaptive_pairs(mem[c], W[c].to(torch.int32), bound, k, Q)
        apply_pairs(W[c], plus, minus, bound)
        delta = W[c].to(torch.int64) - before.to(torch.int64)
        mem[c] -= Q * delta
        budget["kept_pairs"] += int(plus.numel())
        budget["proposed_pairs"] += k
        budget["rows_kept_zero"] += int(plus.numel() == 0)
        budget["rows_full_quota"] += int(plus.numel() == k)
    budget["active_rows"] = len(active)
    return budget
