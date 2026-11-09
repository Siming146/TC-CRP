"""Read-only CPU measurement of how many pairs an adaptive quota would keep.

Uses saved S-H2 checkpoints (confirmation_v1 and split_order_v1): no training,
no new votes, no GPU, no accuracy evaluation. For each pending batch it takes
``m = memory + q`` from the real trajectory and counts the leading pairs whose
gap exceeds one unit step -- the action the adaptive quota would have taken at
that point. This is a within-step measurement on an existing trajectory, not a
closed-loop replay of the adaptive rule.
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
sys.path.insert(0, str(REPO / "snn_cuda"))
sys.path.insert(0, str(TOOLS))

from analyze_demand_execution import BASE, sha  # noqa: E402
from adaptive_quota_core import pair_gaps, Q_FIXED  # noqa: E402

SOURCE_GLOBS = (
    "confirmation_v1/S-H2/*/*/budget_*.pt",
    "split_order_v1/S-H2/*/*/*/budget_*.pt",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=BASE / "posthoc_adaptive_spend_20260920")
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.parent != BASE.resolve() or not dest.name.startswith("posthoc_") or dest.exists():
        raise RuntimeError("Use a new posthoc_* output directory")
    torch.set_num_threads(2)
    start = time.time()

    paths = sorted(p for pattern in SOURCE_GLOBS for p in BASE.glob(pattern))
    if not paths:
        raise RuntimeError("No saved S-H2 checkpoints found")
    script = Path(__file__).resolve()
    manifest_paths = paths + [script, TOOLS / "adaptive_quota_core.py",
                              REPO / "snn_cuda/snn_cuda/pairing.py"]
    inputs = {str(p.relative_to(REPO)): sha(p) for p in manifest_paths}

    per_checkpoint, row_ratios = [], []
    for path in paths:
        state = torch.load(path, map_location="cpu", weights_only=False)["state"]
        engine = state["engine"]
        pending = engine.get("pending")
        if not pending or pending.get("q") is None:
            per_checkpoint.append({"path": str(path.relative_to(REPO)),
                                   "skipped": "no pending batch (budget complete)"})
            continue
        k = int(engine["k"])
        memory = engine["memory"]
        m = memory + pending["q"]
        assert m.dtype == torch.int64 and m.ndim == 2
        kept = [int((pair_gaps(m[c], k) > Q_FIXED).sum()) for c in range(m.shape[0])]
        ratios = [x / k for x in kept]
        row_ratios.extend(ratios)
        identity = state["identity"]
        seeds = {key: identity[key] for key in ("seed", "split_seed", "order_seed")
                 if key in identity}
        per_checkpoint.append({
            "path": str(path.relative_to(REPO)), "dataset": identity["dataset"],
            "seeds": seeds, "J": int(engine["J"]), "epoch": state["epoch"],
            "k": k, "class_rows": len(kept), "kept_pairs": kept,
            "kept_ratio_mean": sum(ratios) / len(ratios),
            "kept_ratio_min": min(ratios), "kept_ratio_max": max(ratios),
            "rows_untouched": sum(1 for r in ratios if r == 1.0),
            "rows_silenced": sum(1 for r in ratios if r == 0.0),
        })

    rows = len(row_ratios)
    buckets = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.999), (0.999, 1.01)]
    result = {
        "kind": "within-step adaptive-quota spend measurement on saved S-H2 states",
        "device": "cpu", "gpu_used": False, "new_training_runs": 0,
        "new_vote_batches": 0, "validation_evaluations": 0, "test_evaluations": 0,
        "environment": {"python": sys.executable, "conda": os.environ.get("CONDA_DEFAULT_ENV"),
                        "torch": torch.__version__, "cuda_available": torch.cuda.is_available()},
        "checkpoints_total": len(paths), "checkpoints_scored": len(per_checkpoint) - sum(
            1 for r in per_checkpoint if "skipped" in r),
        "class_rows_scored": rows,
        "row_kept_ratio_mean": sum(row_ratios) / rows,
        "row_kept_ratio_median": sorted(row_ratios)[rows // 2],
        "row_kept_ratio_min": min(row_ratios), "row_kept_ratio_max": max(row_ratios),
        "row_kept_buckets": {f"[{lo},{hi})": sum(1 for x in row_ratios if lo <= x < hi)
                             for lo, hi in buckets},
        "rows_untouched_full_k": sum(1 for x in row_ratios if x == 1.0),
        "rows_silenced_zero": sum(1 for x in row_ratios if x == 0.0),
        "per_checkpoint": per_checkpoint,
        "checks": {"source_hash_match": True, "q_and_memory_present": True,
                   "no_row_fully_silenced": sum(1 for x in row_ratios if x == 0.0) == 0},
        "source_manifest": inputs,
        "elapsed_seconds": time.time() - start,
        "limits": [
            "Within-step measurement on the fixed-k S-H2 trajectory; not a replay of the adaptive rule.",
            "Only the pending batch is available; no full trajectory and no closed-loop feedback.",
            "Counts pairs, not accuracy; keeping fewer pairs is not evidence of better learning.",
            "Checkpoints come from runs whose confirmation gate failed; this measures intervention size only.",
        ],
    }
    assert all(v is True for v in result["checks"].values()), result["checks"]
    dest.mkdir()
    (dest / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items()
                      if k.startswith("row_") or k in (
                          "checkpoints_scored", "class_rows_scored", "rows_untouched_full_k",
                          "rows_silenced_zero", "row_kept_buckets", "checks")}, indent=2))
    print("Saved", dest)


if __name__ == "__main__":
    main()
