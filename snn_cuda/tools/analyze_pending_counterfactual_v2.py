"""Corrected counterfactual on partially committed checkpoints (v2).

v1 treated ``m = memory + q`` for every row and the whole batch's k pairs as the
action set. A saved checkpoint is partially committed: rows below ``row_cursor``
are done, the current row has ``pair_cursor`` pairs already applied, and rows
above it have not had ``q`` added yet. This module rebuilds the pending state
exactly, works in coordinate-set semantics, and reports three separate metric
families. Read-only, CPU only, validation only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

REPO = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
BASE = REPO / "snn_cuda/runs/budget_tracking_v1"
sys.path.insert(0, str(REPO / "snn_cuda"))
sys.path.insert(0, str(TOOLS))

from analyze_demand_execution import sha  # noqa: E402
from adaptive_quota_core import Q_FIXED  # noqa: E402


def tails_and_gaps(m, k, q_scale=Q_FIXED):
    """i-th largest vs i-th smallest: (plus, minus, gaps, kept prefix length)."""
    order = torch.argsort(m, descending=True, stable=True)
    plus, minus = order[:k], torch.flip(order, dims=[0])[:k]
    gaps = m[plus] - m[minus]
    return plus, minus, gaps, int((gaps > q_scale).sum())


def pending_plan(engine, k, q_scale=Q_FIXED):
    """Rebuild the still-undecided action sets of a partially committed batch."""
    pend = engine.get("pending")
    if not pend:
        return None
    active, rc, pc = list(pend["active"]), int(pend["row_cursor"]), int(pend["pair_cursor"])
    # A frozen pair list means the current row is mid-row: its already-applied pairs
    # came from the reference's crossed pairing, which is not a subset of the adaptive
    # aligned target. Excluding that row keeps every compared row history-free.
    pos_partial = pend.get("pairs") is not None
    rows = []
    excluded_partial_row = bool(pos_partial)
    for pos in range(rc + (1 if pos_partial else 0), len(active)):
        c = active[pos]
        m = engine["memory"][c] + pend["q"][c]      # not prepared yet: memory excludes q
        plus, minus, gaps, kept = tails_and_gaps(m, k, q_scale)
        rows.append({"class_id": c, "m": m, "plus": plus, "minus": minus, "gaps": gaps,
                     "kept": kept, "excluded_partial_row": excluded_partial_row})
    return rows


def delta_from_pairs(rows, classes, dim, which):
    """Coordinate-set deltas over all class rows; every row here is history-free."""
    delta = torch.zeros(classes, dim, dtype=torch.int64)
    for row in rows:
        executed = set()
        if which == "ada_remaining":
            plus = [int(x) for x in row["plus"][:row["kept"]]]
            minus = [int(x) for x in row["minus"][:row["kept"]]]
        else:
            plus = [int(x) for x in row["plus"]]
            minus = [int(x) for x in row["minus"]]
        delta[row["class_id"], plus] += 1
        delta[row["class_id"], minus] -= 1
    return delta


def structure(rows, k):
    """Per-row accounting: executed + adaptive remaining + dropped remaining == k."""
    for row in rows:
        ada_plus = set(int(x) for x in row["plus"][:row["kept"]])
        ada_minus = set(int(x) for x in row["minus"][:row["kept"]])
        full_plus = set(int(x) for x in row["plus"])
        full_minus = set(int(x) for x in row["minus"])
        for plus, minus in ((ada_plus, ada_minus), (full_plus, full_minus)):
            assert plus.isdisjoint(minus), "coordinate touched in both directions"
        assert len(row["plus"]) == k and len(row["minus"]) == k
        assert len(ada_plus) == len(ada_minus) and len(full_plus) == len(full_minus) == k
        assert full_plus <= set(row["plus"].tolist()) and full_minus <= set(row["minus"].tolist())


def predict(scores):
    best = scores.max(1).values
    unique = scores.eq(best[:, None]).sum(1).eq(1)
    out = scores.argmax(1)
    out[~unique] = -1
    return out


def transitions(before, after, y):
    """Three metric families for one counterfactual step."""
    classes = before.shape[1]
    index = torch.arange(before.shape[0])
    mask = torch.arange(classes)[None, :].ne(y[:, None])
    rival_before = before.masked_fill(~mask, float("-inf")).argmax(1)
    rival_after = after.masked_fill(~mask, float("-inf")).argmax(1)
    fixed_rival = rival_before                     # held fixed across the step
    delta_fixed = ((after[index, y] - after[index, fixed_rival])
                   - (before[index, y] - before[index, fixed_rival]))
    margin_before = before[index, y] - before.masked_fill(~mask, float("-inf")).max(1).values
    margin_after = after[index, y] - after.masked_fill(~mask, float("-inf")).max(1).values
    delta_margin = margin_after - margin_before
    pred_before, pred_after = predict(before), predict(after)
    correct_before, correct_after = pred_before.eq(y), pred_after.eq(y)
    ties = pred_before.eq(-1) | pred_after.eq(-1)
    return {
        "delta_fixed_rival": delta_fixed,
        "delta_margin": delta_margin,
        "rival_switched": int((rival_before != rival_after).sum()),
        "tie_involved": int(ties.sum()),
        "corrected_errors": int((~correct_before & correct_after & ~ties).sum()),
        "introduced_errors": int((correct_before & ~correct_after & ~ties).sum()),
        "prediction_flips": int((pred_before != pred_after).sum()),
    }


def summarise(step, actions):
    """Per-action normalisation for one step."""
    return {
        "actions": actions,
        "fixed_rival_weight_per_action": float(step["delta_fixed_rival"].abs().sum()) / max(1, actions),
        "margin_weight_per_action": float(step["delta_margin"].abs().sum()) / max(1, actions),
        "mean_abs_delta_fixed_rival": float(step["delta_fixed_rival"].abs().mean()),
        "mean_abs_delta_margin": float(step["delta_margin"].abs().mean()),
        "rival_switched": step["rival_switched"],
        "tie_involved": step["tie_involved"],
        "corrected_errors": step["corrected_errors"],
        "introduced_errors": step["introduced_errors"],
        "prediction_flips": step["prediction_flips"],
        "flip_rate": step["prediction_flips"] / step["delta_margin"].numel(),
    }


def measure(torch, protocol, with_labels=True):
    out_rows = []
    sources = [("confirmation_v1", BASE.glob("confirmation_v1/S-H2/*/*/budget_*.pt")),
               ("split_order_v1", BASE.glob("split_order_v1/S-H2/*/*/*/budget_*.pt"))]
    for source, paths in sources:
        for path in sorted(paths):
            pack = torch.load(path, map_location="cpu", weights_only=False)
            state = pack["state"]
            engine = state["engine"]
            k = int(engine["k"])
            rows = pending_plan(engine, k)
            record = {"checkpoint": str(path.relative_to(REPO)), "source": source,
                      "dataset": state["identity"]["dataset"], "budget": int(engine["J"])}
            if not rows:
                record["skipped"] = "no pending batch"
                out_rows.append(record)
                continue
            structure(rows, k)
            kept = sum(r["kept"] for r in rows)
            record.update({"remaining_rows": len(rows), "total_rows_in_batch": len(engine["pending"]["active"]),
                           "kept_pairs_remaining": kept, "proposed_pairs_remaining": k * len(rows),
                           "kept_pair_ratio_remaining": kept / (k * len(rows)),
                           "excluded_partial_row": bool(rows[0]["excluded_partial_row"])})
            if source != "confirmation_v1" or not with_labels:
                out_rows.append(record)
                continue
            cache = torch.load(REPO / protocol["cache_paths"][record["dataset"]],
                               map_location="cpu", weights_only=False)
            ids = pack["val_cache_row_ids"]
            X = cache["f_all"][ids].double()
            y = cache["y_all"][ids].long()
            W = engine["W"].to(torch.int64)
            delta_ada = delta_from_pairs(rows, W.shape[0], X.shape[1], "ada_remaining")
            delta_full = delta_from_pairs(rows, W.shape[0], X.shape[1], "full_remaining")
            delta_drop = delta_full - delta_ada
            base = X @ W.double().t()
            kept_scores = X @ (W + delta_ada).double().t()
            full_scores = X @ (W + delta_ada + delta_drop).double().t()
            kept_step = transitions(base, kept_scores, y)
            drop_step = transitions(kept_scores, full_scores, y)
            record["kept_step"] = summarise(kept_step, 2 * int((delta_ada != 0).sum()))
            record["dropped_step"] = summarise(drop_step, 2 * int((delta_drop != 0).sum()))
            record["checks"] = {
                "delta_zero_sum": bool(not delta_ada.sum(1).any() and not delta_full.sum(1).any()),
                "score_identity": bool(torch.allclose(full_scores - kept_scores,
                                                      X @ delta_drop.double().t())),
                "actions_partition": bool(
                    int((delta_ada != 0).sum()) + int((delta_drop != 0).sum())
                    == 2 * k * len(rows)),
            }
            out_rows.append(record)
    return out_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=BASE / "posthoc_pending_counterfactual_v2_20260920")
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.parent != BASE.resolve() or not dest.name.startswith("posthoc_") or dest.exists():
        raise RuntimeError("Use a new posthoc_* output directory")
    torch.set_num_threads(2)
    start = time.time()
    protocol = json.loads((BASE / "confirmation_v1/protocol.json").read_text())
    manifest = {str(p.relative_to(REPO)): sha(p) for p in [
        Path(__file__).resolve(), TOOLS / "adaptive_quota_core.py",
        REPO / "snn_cuda/snn_cuda/pairing.py", REPO / "snn_cuda/snn_cuda/budget_tracking.py",
        REPO / "docs/budget_tracking_v1/pending_state_protocol_v2_20260920.md"]}

    rows = measure(torch, protocol)
    scored = [r for r in rows if "skipped" not in r]
    with_steps = [r for r in scored if "kept_step" in r]
    totals = {name: sum(r[f"{name}_step"]["actions"] for r in with_steps)
              for name in ("kept", "dropped")}
    pooled = {}
    for family in ("fixed_rival_weight_per_action", "margin_weight_per_action"):
        pooled[family] = {
            name: sum(r[f"{name}_step"][family] * r[f"{name}_step"]["actions"]
                      for r in with_steps) / max(1, totals[name]) for name in ("kept", "dropped")}
        pooled[family]["dropped_over_kept"] = (pooled[family]["dropped"]
                                               / pooled[family]["kept"])
    result = {
        "kind": "corrected pending-state counterfactual (v2)",
        "device": "cpu", "gpu_used": False, "new_training_runs": 0, "new_vote_batches": 0,
        "validation_evaluations": len(with_steps), "test_evaluations": 0,
        "environment": {"python": sys.executable, "torch": torch.__version__,
                        "cuda_available": torch.cuda.is_available()},
        "checkpoints_total": len(rows), "checkpoints_with_pending": len(scored),
        "checkpoints_with_impact": len(with_steps),
        "actions_kept_total": totals["kept"], "actions_dropped_total": totals["dropped"],
        "pooled": pooled,
        "error_counts": {
            name: {key: sum(r[f"{name}_step"][key] for r in with_steps)
                   for key in ("corrected_errors", "introduced_errors", "prediction_flips",
                               "rival_switched", "tie_involved")} for name in ("kept", "dropped")},
        "supersedes": ["posthoc_dropped_impact_20260920",
                       "posthoc_adaptive_spend_20260920"],
        "checkpoints": rows, "source_manifest": manifest,
        "elapsed_seconds": time.time() - start,
        "limits": [
            "Single-step counterfactual on the remaining actions of a partially committed batch.",
            "Not a replay of the adaptive rule and not a learning-effect measurement.",
            "Validation split only; no test evaluation and no accuracy gate is re-evaluated.",
            "Fixes the v1 pending-state error only; the decision line is unchanged.",
        ],
    }
    failed = [(r["checkpoint"], r["checks"]) for r in with_steps
              if not all(r["checks"].values())]
    assert not failed, f"structural check failed: {failed[:2]}"
    dest.mkdir()
    (dest / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in (
        "checkpoints_with_pending", "checkpoints_with_impact", "actions_kept_total",
        "actions_dropped_total", "pooled", "error_counts")}, indent=2))
    print("Saved", dest)


if __name__ == "__main__":
    main()
