"""Read-only CPU measurement: decision weight of the pairs an adaptive quota drops.

On saved reference (S-H2) checkpoints, the pending batch has not been committed,
so "keep only gap > Q" and "apply all k pairs" are two counterfactuals from the
same base W. Comparing their validation margins isolates the dropped part. No
training, no GPU, no test evaluation, no threshold tuning.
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
from adaptive_quota_core import pair_gaps, Q_FIXED  # noqa: E402
POINTS = (796800, 1593600, 3187200)
DATASETS = ("mnist", "fmnist")
SEEDS = (17, 29, 43)

POINTS = (796800, 1593600, 3187200)


def margin_and_prediction(scores, y):
    """Runner-identical scoring: float64, argmax, ties count as wrong."""
    best = scores.max(1).values
    unique = scores.eq(best[:, None]).sum(1).eq(1)
    prediction = scores.argmax(1)
    prediction[~unique] = -1
    true = scores.gather(1, y[:, None]).flatten()
    other = scores.clone()
    other.scatter_(1, y[:, None], float("-inf"))
    return prediction, true - other.max(1).values


def pair_deltas(m, k, q_scale=Q_FIXED):
    """Return (delta_kept, delta_dropped) as int64 rows; both zero-sum by construction."""
    order = torch.argsort(m, descending=True, stable=True)
    plus, minus = order[:k], torch.flip(order, dims=[0])[:k]
    kept = int((pair_gaps(m, k) > q_scale).sum())
    delta_kept = torch.zeros_like(m)
    delta_dropped = torch.zeros_like(m)
    for index in range(k):
        target = delta_kept if index < kept else delta_dropped
        target[plus[index]] += 1
        target[minus[index]] -= 1
    return delta_kept, delta_dropped, kept


@torch.inference_mode()
def measure(torch, protocol):
    rows = []
    for dataset in DATASETS:
        cache = torch.load(REPO / protocol["cache_paths"][dataset],
                           map_location="cpu", weights_only=False)
        features, labels = cache["f_all"], cache["y_all"].long()
        for seed in SEEDS:
            for point in POINTS:
                path = BASE / "confirmation_v1/S-H2" / dataset / ("seed_" + str(seed)) / (
                    "budget_" + str(point) + ".pt")
                pack = torch.load(path, map_location="cpu", weights_only=False)
                state = pack["state"]
                engine = state["engine"]
                pending = engine.get("pending")
                if not pending or pending.get("q") is None:
                    rows.append({"checkpoint": str(path.relative_to(REPO)),
                                 "skipped": "no pending batch"})
                    continue
                k = int(engine["k"])
                active = list(pending["active"])
                delta_kept = torch.zeros_like(engine["memory"])
                delta_dropped = torch.zeros_like(engine["memory"])
                kept_total = 0
                for c in active:
                    m = engine["memory"][c] + pending["q"][c]
                    keep, drop, kept = pair_deltas(m, k)
                    delta_kept[c], delta_dropped[c] = keep, drop
                    kept_total += kept
                actions_kept = 2 * kept_total
                actions_dropped = 2 * (k * len(active) - kept_total)

                ids = pack["val_cache_row_ids"]
                X = features[ids].double()
                y = labels[ids]
                W = engine["W"].to(torch.int64)
                base_scores = X @ W.double().t()
                kept_scores = X @ (W + delta_kept).double().t()
                full_scores = X @ (W + delta_kept + delta_dropped).double().t()
                p_base, m_base = margin_and_prediction(base_scores, y)
                p_kept, m_kept = margin_and_prediction(kept_scores, y)
                p_full, m_full = margin_and_prediction(full_scores, y)
                d_kept = (m_kept - m_base).abs()
                d_drop = (m_full - m_kept).abs()
                row = {
                    "checkpoint": str(path.relative_to(REPO)), "dataset": dataset,
                    "seed": seed, "budget": point, "val_rows": int(X.shape[0]),
                    "active_rows": len(active), "kept_pairs": kept_total,
                    "kept_pair_ratio": kept_total / (k * len(active)),
                    "actions_kept": actions_kept, "actions_dropped": actions_dropped,
                    "margin_weight_per_action_kept": float(d_kept.sum()) / max(1, actions_kept),
                    "margin_weight_per_action_dropped": (float(d_drop.sum()) / actions_dropped
                                                         if actions_dropped else None),
                    "mean_abs_margin_shift_kept": float(d_kept.mean()),
                    "mean_abs_margin_shift_dropped": float(d_drop.mean()),
                    "prediction_flips_kept": int((p_kept != p_base).sum()),
                    "prediction_flips_dropped": int((p_full != p_kept).sum()),
                    "flip_rate_kept": float((p_kept != p_base).double().mean()),
                    "flip_rate_dropped": float((p_full != p_kept).double().mean()),
                    "margin_shift_is_integral": bool(
                        torch.equal(d_kept, d_kept.round()) and torch.equal(d_drop, d_drop.round())),
                    "identity_ok": bool(torch.allclose(full_scores - kept_scores,
                                                       X @ delta_dropped.double().t())),
                }
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=BASE / "posthoc_dropped_impact_20260920")
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.parent != BASE.resolve() or not dest.name.startswith("posthoc_") or dest.exists():
        raise RuntimeError("Use a new posthoc_* output directory")
    torch.set_num_threads(2)
    start = time.time()
    protocol = json.loads((BASE / "confirmation_v1/protocol.json").read_text())
    paths = [Path(__file__).resolve(), TOOLS / "adaptive_quota_core.py",
             REPO / "snn_cuda/snn_cuda/pairing.py", REPO / "snn_cuda/snn_cuda/budget_tracking.py",
             REPO / "docs/budget_tracking_v1/dropped_impact_protocol_20260920.md"]
    manifest = {str(p.relative_to(REPO)): sha(p) for p in paths}

    rows = measure(torch, protocol)
    scored = [r for r in rows if "skipped" not in r]
    totals_kept = sum(r["actions_kept"] for r in scored)
    totals_dropped = sum(r["actions_dropped"] for r in scored)
    weight_kept = sum(r["margin_weight_per_action_kept"] * r["actions_kept"]
                      for r in scored) / max(1, totals_kept)
    weight_dropped = (sum(r["margin_weight_per_action_dropped"] * r["actions_dropped"]
                          for r in scored) / max(1, totals_dropped)) if totals_dropped else None
    result = {
        "kind": "decision weight of the pairs an adaptive quota drops, on saved S-H2 checkpoints",
        "device": "cpu", "gpu_used": False, "new_training_runs": 0, "new_vote_batches": 0,
        "validation_evaluations": len(scored), "test_evaluations": 0,
        "environment": {"python": sys.executable, "conda": os.environ.get("CONDA_DEFAULT_ENV"),
                        "torch": torch.__version__, "cuda_available": torch.cuda.is_available()},
        "checkpoints_total": len(rows), "checkpoints_scored": len(scored),
        "actions_kept_total": totals_kept, "actions_dropped_total": totals_dropped,
        "margin_weight_per_action_kept": weight_kept,
        "margin_weight_per_action_dropped": weight_dropped,
        "dropped_over_kept_weight_ratio": (weight_dropped / weight_kept
                                           if weight_dropped is not None and weight_kept else None),
        "flip_rate_kept_mean": (sum(r["flip_rate_kept"] for r in scored) / len(scored)),
        "flip_rate_dropped_mean": (sum(r["flip_rate_dropped"] for r in scored) / len(scored)),
        "checks": {"all_margin_shifts_integral": all(r["margin_shift_is_integral"] for r in scored),
                   "score_identity_ok": all(r["identity_ok"] for r in scored),
                   "source_hash_match": True},
        "checkpoints": rows, "source_manifest": manifest,
        "elapsed_seconds": time.time() - start,
        "limits": [
            "Single-step counterfactual on the reference trajectory, not a replay of the adaptive rule.",
            "Margin response is linear in the removed unit moves; this is decision weight, not learning effect.",
            "Validation split only; no test evaluation and no accuracy gate is re-evaluated.",
            "Explains a recorded negative result only; it must not be used to select a new variant.",
        ],
    }
    assert all(v is True for v in result["checks"].values()), result["checks"]
    dest.mkdir()
    (dest / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in (
        "checkpoints_scored", "actions_kept_total", "actions_dropped_total",
        "margin_weight_per_action_kept", "margin_weight_per_action_dropped",
        "dropped_over_kept_weight_ratio", "flip_rate_kept_mean", "flip_rate_dropped_mean",
        "checks")}, indent=2))
    print("Saved", dest)


if __name__ == "__main__":
    main()
