"""Does the dropped part still move along the learning signal? (corrected state)

Reuses the corrected pending-state traversal of ``analyze_pending_counterfactual_v2``
instead of rebuilding it. For every history-free remaining row it compares the kept
and dropped pairs on their projection onto the batch's own calibrated demand
``z = q / Q`` -- the signal that actually drives this rule -- and on how often that
projection points the right way. Read-only, CPU only, validation split only.

Definitions fixed here before running (this file is hashed into the run manifest):
  * demand projection of a pair (p, n) is ``z[p] - z[n]``: the inner product of that
    unit move with the row's demand direction.
  * per-action projection sums the pair projections and divides by 2*pairs.
  * direction-correct fraction counts pairs with ``z[p] - z[n] > 0``.
  * tracking gap of the pair is ``m[p] - m[n]``, reported only to contrast the two
    criteria; the pair is "tracking-kept" exactly when this exceeds Q.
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
from analyze_pending_counterfactual_v2 import pending_plan  # noqa: E402

DATASETS = ("mnist", "fmnist")


def row_alignment(engine, plan):
    """Kept vs dropped pairs of one row, on the demand direction and on the gap."""
    q = engine["pending"]["q"][plan["class_id"]]
    z = q.double() / Q_FIXED
    plus, minus = plan["plus"], plan["minus"]
    projection = z[plus] - z[minus]                     # inner product with the demand
    gap = plan["gaps"].double() / Q_FIXED
    kept = plan["kept"]
    return {
        "kept_pairs": kept,
        "dropped_pairs": int(plus.numel()) - kept,
        "kept_projection_sum": float(projection[:kept].sum()),
        "dropped_projection_sum": float(projection[kept:].sum()),
        "kept_positive_pairs": int((projection[:kept] > 0).sum()),
        "dropped_positive_pairs": int((projection[kept:] > 0).sum()),
        "kept_gap_mean": float(gap[:kept].mean()) if kept else None,
        "dropped_gap_mean": float(gap[kept:].mean()) if kept < plus.numel() else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=BASE / "posthoc_demand_alignment_20260920")
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.parent != BASE.resolve() or not dest.name.startswith("posthoc_") or dest.exists():
        raise RuntimeError("Use a new posthoc_* output directory")
    torch.set_num_threads(2)
    start = time.time()

    records, totals = [], {"kept": 0.0, "dropped": 0.0, "kept_pairs": 0, "dropped_pairs": 0,
                           "kept_pos": 0, "dropped_pos": 0}
    for path in sorted(BASE.glob("confirmation_v1/S-H2/*/*/budget_*.pt")):
        pack = torch.load(path, map_location="cpu", weights_only=False)
        state = pack["state"]
        engine = state["engine"]
        plans = pending_plan(engine, int(engine["k"]))
        if not plans:
            continue
        per_row = [row_alignment(engine, plan) for plan in plans]
        kept_pairs = sum(r["kept_pairs"] for r in per_row)
        dropped_pairs = sum(r["dropped_pairs"] for r in per_row)
        kept_proj = sum(r["kept_projection_sum"] for r in per_row)
        dropped_proj = sum(r["dropped_projection_sum"] for r in per_row)
        kept_pos = sum(r["kept_positive_pairs"] for r in per_row)
        dropped_pos = sum(r["dropped_positive_pairs"] for r in per_row)
        totals["kept"] += kept_proj
        totals["dropped"] += dropped_proj
        totals["kept_pairs"] += kept_pairs
        totals["dropped_pairs"] += dropped_pairs
        totals["kept_pos"] += kept_pos
        totals["dropped_pos"] += dropped_pos
        records.append({
            "checkpoint": str(path.relative_to(REPO)), "dataset": state["identity"]["dataset"],
            "budget": int(engine["J"]), "remaining_rows": len(plans),
            "excluded_partial_row": bool(plans[0]["excluded_partial_row"]),
            "kept_pairs": kept_pairs, "dropped_pairs": dropped_pairs,
            "kept_projection_per_action": kept_proj / max(1, 2 * kept_pairs),
            "dropped_projection_per_action": dropped_proj / max(1, 2 * dropped_pairs),
            "kept_direction_correct_fraction": kept_pos / max(1, kept_pairs),
            "dropped_direction_correct_fraction": dropped_pos / max(1, dropped_pairs),
            "kept_gap_mean": sum((r["kept_gap_mean"] or 0.0) * r["kept_pairs"] for r in per_row)
            / max(1, kept_pairs),
            "dropped_gap_mean": sum((r["dropped_gap_mean"] or 0.0) * r["dropped_pairs"] for r in per_row)
            / max(1, dropped_pairs),
            "rows": per_row,
        })

    result = {
        "kind": "demand-direction alignment of kept vs dropped pairs (corrected pending state)",
        "device": "cpu", "gpu_used": False, "new_training_runs": 0, "new_vote_batches": 0,
        "test_evaluations": 0,
        "environment": {"python": sys.executable, "torch": torch.__version__,
                        "cuda_available": torch.cuda.is_available()},
        "checkpoints": len(records),
        "kept_pairs_total": totals["kept_pairs"], "dropped_pairs_total": totals["dropped_pairs"],
        "kept_projection_per_action": totals["kept"] / max(1, 2 * totals["kept_pairs"]),
        "dropped_projection_per_action": totals["dropped"] / max(1, 2 * totals["dropped_pairs"]),
        "kept_direction_correct_fraction": totals["kept_pos"] / max(1, totals["kept_pairs"]),
        "dropped_direction_correct_fraction": totals["dropped_pos"] / max(1, totals["dropped_pairs"]),
        "definitions": {
            "projection": "inner product of the unit pair move with z = q/Q for that row",
            "per_action": "summed projection divided by 2*pairs",
            "direction_correct": "pair projection > 0",
            "source_traversal": "analyze_pending_counterfactual_v2.pending_plan (reused, not rebuilt)",
        },
        "source_manifest": {str(p.relative_to(REPO)): sha(p) for p in [
            Path(__file__).resolve(), TOOLS / "adaptive_quota_core.py",
            TOOLS / "analyze_pending_counterfactual_v2.py",
            REPO / "snn_cuda/snn_cuda/pairing.py"]},
        "elapsed_seconds": time.time() - start,
        "limits": [
            "Within-step measurement on the reference trajectory's remaining rows.",
            "Projection onto the demand is a property of the action, not a learning outcome.",
            "Validation checkpoints only; no test evaluation and no accuracy gate re-evaluated.",
            "Explains a recorded negative result; it must not be used to select a new variant.",
        ],
    }
    result["dropped_over_kept_projection"] = (
        result["dropped_projection_per_action"] / result["kept_projection_per_action"]
        if result["kept_projection_per_action"] else None)
    dest.mkdir()
    (dest / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in (
        "checkpoints", "kept_pairs_total", "dropped_pairs_total",
        "kept_projection_per_action", "dropped_projection_per_action",
        "dropped_over_kept_projection", "kept_direction_correct_fraction",
        "dropped_direction_correct_fraction")}, indent=2))
    print("Saved", dest)


if __name__ == "__main__":
    main()
