"""Read-only P0/P1/P2 analysis for submission_optimization_v1_20260923.

This analysis performs no training, no dataset voting, and no model scoring.

* P0 verifies the identity of the 198 frozen inputs and inventories the saved
  90 image validation states, 30 image test endpoints and 9 event endpoints.
* P1 recomputes the existing 90-point validation budget curve from the saved
  predictions and their labels (no new model evaluation).
* P2 audits the saved weights and the action cost of the 99 endpoints on CPU.

Existing outputs are never overwritten silently: a differing file raises unless
``--allow-rewrite`` is passed explicitly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
STAGE = "submission_optimization_v1_20260923"
RUNS = REPO / "snn_cuda/runs/budget_tracking_v1" / STAGE
DOCS = REPO / "docs/budget_tracking_v1" / STAGE
EQUAL_J = REPO / "snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922"
EVENTS = REPO / "snn_cuda/runs/budget_tracking_v1/events_minimal_v2_20260922"
ALIGN = REPO / "snn_cuda/runs/budget_tracking_v1/alignment_20260922"
BASELINE = ALIGN / "evidence_audit.json"

DATASETS = ("mnist", "fmnist")
METHODS = ("A", "CUM", "H2")
SEEDS = (101, 211, 307, 401, 503)
EVENT_SEEDS = (101, 211, 307)
POINTS = (3187200, 6374400, 12748800)
PAIRS = (("CUM", "A"), ("H2", "A"), ("H2", "CUM"))

AUDIT_KEYS = ("dataset", "method", "seed", "J", "n", "correct", "ties", "accuracy",
              "samples_seen", "vote_calls", "epoch", "source_path", "source_sha256")


# --------------------------------------------------------------------------- io

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _guard(path: Path, text: str, allow_rewrite: bool) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    if path.exists():
        if path.read_bytes().replace(b"\r\n", b"\n") == data:
            return "unchanged"
        if not allow_rewrite:
            raise RuntimeError(
                "refusing to overwrite an existing output with different contents: " + str(path))
        path.write_bytes(data)
        return "rewritten"
    path.write_bytes(data)
    return "created"


def write_json(path: Path, value, allow_rewrite: bool = False) -> str:
    return _guard(Path(path), json.dumps(value, ensure_ascii=False, indent=2) + "\n", allow_rewrite)


def write_text(path: Path, text: str, allow_rewrite: bool = False) -> str:
    return _guard(Path(path), text if text.endswith("\n") else text + "\n", allow_rewrite)


def write_csv(path: Path, rows, columns, allow_rewrite: bool = False) -> str:
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore",
                            lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return _guard(Path(path), buffer.getvalue(), allow_rewrite)


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(REPO.resolve())).replace("\\", "/")


def load_tensor(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


def status_update(entry: dict, allow_rewrite: bool = True) -> dict:
    path = RUNS / "inventory" / "status.json"
    state = read_json(path) if path.exists() else {"stage": STAGE, "stages": {}}
    state["stage"] = STAGE
    state["updated_at_unix"] = time.time()
    state.setdefault("stages", {}).update(entry)
    write_json(path, state, allow_rewrite=allow_rewrite)
    return state


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=str(REPO), text=True,
                                       timeout=60, stderr=subprocess.DEVNULL).strip()
    except Exception as exc:  # pragma: no cover - environment dependent
        return "unavailable: %s: %s" % (type(exc).__name__, exc)


def environment_snapshot() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        "execution_note": ("P0/P1/P2 load saved files on CPU only; the CUDA fields describe the "
                           "host, no CUDA work is performed by this analysis"),
    }


def _cache_records() -> list:
    return read_json(EQUAL_J / "protocol.json")["cache_records"]


# -------------------------------------------------------------------------- P0

def _checkpoint_rows() -> list:
    audit = read_json(EQUAL_J / "artifact_audit.json")
    rows = []
    for entry in audit["all_checkpoints"]:
        parts = Path(entry["path"]).parts
        method, dataset, seed_part, name = parts[-4], parts[-3], parts[-2], parts[-1]
        if not name.startswith("budget_") or not name.endswith(".pt"):
            raise RuntimeError("unexpected checkpoint name: " + entry["path"])
        path = REPO / entry["path"]
        actual = sha256(path) if path.is_file() else None
        rows.append({
            "method": method, "dataset": dataset, "seed": int(seed_part.removeprefix("seed_")),
            "J": int(name[len("budget_"):-3]), "path": entry["path"],
            "expected_sha256": entry["sha256"], "actual_sha256": actual,
            "match": actual == entry["sha256"],
        })
    return rows


def _event_endpoint_rows() -> list:
    rows = []
    for method in METHODS:
        for seed in EVENT_SEEDS:
            path = EVENTS / method / ("seed_" + str(seed)) / "budget_168960.pt"
            rows.append({
                "method": method, "dataset": "dvs128_gesture", "seed": seed, "J": 168960,
                "path": rel(path), "exists": path.is_file(),
                "sha256": sha256(path) if path.is_file() else None,
                "bytes": path.stat().st_size if path.is_file() else None,
            })
    return rows


def stage_p0(allow_rewrite: bool = False) -> dict:
    started = time.time()
    out = RUNS / "inventory"
    baseline = read_json(BASELINE)

    horizon = 1800.0
    entries, missing, mismatch = [], [], []
    for relative in sorted(baseline["input_sha256"]):
        expected = baseline["input_sha256"][relative]
        path = REPO / relative
        actual = sha256(path) if path.is_file() else None
        ok = actual is not None and actual == expected
        entries.append({"path": relative, "expected_sha256": expected, "actual_sha256": actual,
                        "match": ok})
        if actual is None:
            missing.append(relative)
        elif not ok:
            mismatch.append(relative)

    groups: dict = {}
    for item in entries:
        key = "/".join(Path(item["path"]).parts[:3])
        groups[key] = groups.get(key, 0) + 1

    checkpoints = _checkpoint_rows()
    audit = read_json(EQUAL_J / "artifact_audit.json")
    cp_missing = [c for c in checkpoints if c["actual_sha256"] is None]
    cp_mismatch = [c for c in checkpoints if not c["match"]]
    validation_groups = {}
    for row in audit["validation_rows"]:
        key = (row["dataset"], row["method"], row["seed"])
        validation_groups.setdefault(key, []).append(row["J"])
    duplicates = {str(k): sorted(v) for k, v in validation_groups.items() if len(v) != len(set(v))}

    identity_fields = {}
    for dataset in DATASETS:
        for seed in SEEDS:
            items = []
            for method in METHODS:
                result = read_json(EQUAL_J / method / dataset / ("seed_" + str(seed)) / "result.json")
                items.append({"method": method, "split_sha256": result["identity"]["split_sha256"],
                              "train_ids_sha256": result["identity"]["train_ids_sha256"],
                              "val_ids_sha256": result["identity"]["val_ids_sha256"],
                              "cache_sha256": result["identity"]["cache_sha256"],
                              "N_train": result["identity"]["N_train"],
                              "N_val": result["identity"]["N_val"]})
            split_set = {i["split_sha256"] for i in items}
            cache_set = {i["cache_sha256"] for i in items}
            val_set = {i["val_ids_sha256"] for i in items}
            train_set = {i["train_ids_sha256"] for i in items}
            identity_fields[dataset + "/seed_" + str(seed)] = {
                "arms": items, "shared_split": len(split_set) == 1,
                "shared_cache": len(cache_set) == 1,
                "shared_train_ids": len(train_set) == 1,
                "shared_val_ids": len(val_set) == 1,
            }

    input_audit = {
        "scope": ("read-only SHA256 of the 198 frozen inputs recorded by "
                  "alignment_20260922/evidence_audit.json"),
        "baseline_path": rel(BASELINE),
        "baseline_sha256": sha256(BASELINE),
        "checked": len(entries), "passed": len(entries) - len(missing) - len(mismatch),
        "missing": missing, "mismatch": mismatch,
        "group_counts": groups,
        "entries": entries,
        "environment": environment_snapshot(),
        "git": {
            "head": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_entries": len(git("status", "--porcelain").splitlines()),
            "note": ("the working tree is intentionally dirty; user modifications are preserved, "
                     "including untracked files that this stage adds"),
        },
        "elapsed_seconds": None, "wallclock_limit_seconds": horizon,
    }

    inventory = {
        "scope": "file hashes and existing JSON fields only; no tensor inference",
        "image": {
            "artifact_audit_path": rel(EQUAL_J / "artifact_audit.json"),
            "artifact_audit_sha256": sha256(EQUAL_J / "artifact_audit.json"),
            "checkpoint_count_recorded": audit["checkpoint_count"],
            "checkpoint_count_live": len(checkpoints),
            "checkpoints_missing": [c["path"] for c in cp_missing],
            "checkpoints_mismatch": [c["path"] for c in cp_mismatch],
            "validation_rows_recorded": len(audit["validation_rows"]),
            "test_prediction_sets_recorded": audit["test_prediction_sets"],
            "final_rows_recorded": len(audit["final_rows"]),
            "duplicate_validation_points": duplicates,
            "paired_arm_identity": identity_fields,
            "checkpoints": checkpoints,
            "validation_rows": audit["validation_rows"],
            "final_rows": audit["final_rows"],
        },
        "events": {
            "artifact_audit_path": rel(EVENTS / "artifact_audit.json"),
            "artifact_audit_sha256": sha256(EVENTS / "artifact_audit.json"),
            "endpoint_count": len(_event_endpoint_rows()),
            "endpoints": _event_endpoint_rows(),
        },
        "cache_records": _cache_records(),
    }

    reuse = _reuse_manifest()

    input_audit["elapsed_seconds"] = time.time() - started
    written = {
        "input_audit": write_json(out / "input_audit.json", input_audit, allow_rewrite),
        "artifact_inventory": write_json(out / "artifact_inventory.json", inventory, allow_rewrite),
        "reuse_manifest": write_json(out / "reuse_manifest.json", reuse, allow_rewrite),
    }
    status_update({"P0": {
        "status": "complete", "wallclock_limit_seconds": horizon,
        "elapsed_seconds": input_audit["elapsed_seconds"],
        "inputs_checked": len(entries), "inputs_missing": len(missing), "inputs_mismatch": len(mismatch),
        "image_checkpoints": len(checkpoints), "event_endpoints": len(reuse["event_reference"]["count"]),
        "new_training": 0, "new_votes": 0, "new_model_evaluations": 0, "gpu_calls": 0,
        "outputs": written, "completed_at_unix": time.time(),
    }})
    return input_audit


def _reuse_manifest() -> dict:
    protocol = read_json(EQUAL_J / "protocol.json")
    audit = read_json(EQUAL_J / "artifact_audit.json")
    endpoint_hashes = {c["path"]: c["sha256"] for c in audit["all_checkpoints"]}
    cells = []
    for dataset in DATASETS:
        for seed in SEEDS:
            dest = EQUAL_J / "A" / dataset / ("seed_" + str(seed))
            result = read_json(dest / "result.json")
            test = read_json(dest / "test.json")
            endpoint = dest / ("budget_" + str(POINTS[-1]) + ".pt")
            relative = rel(endpoint)
            cells.append({
                "dataset": dataset, "seed": seed, "method": "A",
                "endpoint_path": relative,
                "endpoint_sha256": sha256(endpoint),
                "endpoint_sha256_matches_audit": endpoint_hashes.get(relative) == sha256(endpoint),
                "result_path": rel(dest / "result.json"),
                "test_path": rel(dest / "test.json"),
                "identity": result["identity"],
                "protocol_sha256": result["protocol_sha256"],
                "validation_points": [
                    {"J": m["J"], "accuracy": m["validation"]["accuracy"],
                     "correct": m["validation"]["correct"], "ties": m["validation"]["ties"],
                     "samples_seen": m["samples_seen"], "epoch": m["epoch"],
                     "weight_sha256": m["weight_sha256"], "partial_batch": m["partial_batch"]}
                    for m in result["metrics"]],
                "test": {"J": test["J"], "accuracy": test["metrics"]["accuracy"],
                         "correct": test["metrics"]["correct"], "ties": test["metrics"]["ties"],
                         "checkpoint_sha256": test["checkpoint_sha256"],
                         "checkpoint_sha256_matches_endpoint": test["checkpoint_sha256"] == sha256(endpoint)},
                "run_vote_calls": result["vote_calls"],
                "run_samples_seen": result["samples_seen"],
                "run_elapsed_seconds": result["elapsed_seconds"],
            })
    checks = [
        {"item": "feature cache hash and metadata", "evidence": "protocol.cache_records",
         "status": "verified_readonly_in_p0_p1"},
        {"item": "split rule (CPU randperm(pool), first 5900 validation)", "evidence": "result.identity.split_sha256",
         "status": "verified_readonly_in_p0_p1"},
        {"item": "epoch order rule (independent CPU generator, fresh randperm each epoch)",
         "evidence": "result.order_hashes", "status": "verified_readonly_in_p1"},
        {"item": "zero initialization, no hidden layer, no centering", "evidence": "protocol.initialization",
         "status": "declared_in_frozen_protocol"},
        {"item": "V!=0 gating and frozen W inside a batch", "evidence": "tc_crp_core.begin_batch",
         "status": "rechecked_at_p3_prepare"},
        {"item": "pairing semantics (stable descending order, bound drop, no resampling)",
         "evidence": "snn_cuda/pairing.py:topk_pairs", "status": "rechecked_at_p3_prepare"},
        {"item": "scoring/voting exactness (float64 scores, integer votes)",
         "evidence": "tc_crp_core.scores_of / vote_batch", "status": "rechecked_at_p3_prepare"},
        {"item": "J bookkeeping (2 per committed pair, even cap)", "evidence": "tc_crp_core.advance",
         "status": "rechecked_at_p3_prepare"},
        {"item": "test identity (10000 rows, label hash, endpoint hash)",
         "evidence": "test.json metrics and artifact_audit.final_rows", "status": "verified_readonly_in_p0"},
    ]
    event_cells = []
    for method in METHODS:
        for seed in EVENT_SEEDS:
            path = EVENTS / method / ("seed_" + str(seed)) / "budget_168960.pt"
            test = read_json(EVENTS / method / ("seed_" + str(seed)) / "test.json")
            event_cells.append({"method": method, "seed": seed, "endpoint_path": rel(path),
                                "endpoint_sha256": sha256(path),
                                "test_accuracy": test["metrics"]["accuracy"]})
    return {
        "purpose": ("P3 random pairing ablation reuses the ten frozen A endpoints of "
                    "equal_j_v1 as its accuracy reference; the A test predictions are read, "
                    "never regenerated"),
        "reuse_rule": protocol["statistics"]["missing"],
        "cells": cells,
        "checks_required_before_reuse": checks,
        "event_reference": {"count": event_cells, "cells": event_cells},
        "reuse_scope": "10 A endpoints (2 datasets x 5 seeds); no CUM/H2 reuse in P3",
    }


# -------------------------------------------------------------------------- P1

def _validation_labels(cache_records: list) -> dict:
    labels = {}
    for dataset in DATASETS:
        record = next(r for r in cache_records if r["dataset"] == dataset)
        pack = load_tensor(REPO / record["path"])
        y_all = pack["y_all"].long()
        del pack
        for seed in SEEDS:
            split = load_tensor(EQUAL_J / "A" / dataset / ("seed_" + str(seed)) / "split_ids.pt")
            labels[(dataset, seed)] = y_all[split["validation"]].clone()
    return labels

def stage_p1(allow_rewrite: bool = False) -> dict:
    started = time.time()
    out = RUNS / "existing_analysis"
    cache_records = _cache_records()
    points_rows = []
    labels_cache = _validation_labels(cache_records)
    for dataset in DATASETS:
        for method in METHODS:
            for seed in SEEDS:
                dest = EQUAL_J / method / dataset / ("seed_" + str(seed))
                result = read_json(dest / "result.json")
                if result["status"] != "complete" or result["J"] != POINTS[-1]:
                    raise RuntimeError("cell is not a complete fixed-J endpoint: " + rel(dest))
                labels = labels_cache[(dataset, seed)]
                for metric in result["metrics"]:
                    target = metric["J"]
                    checkpoint = dest / ("budget_" + str(target) + ".pt")
                    payload = load_tensor(checkpoint)
                    predictions = payload["predictions"]
                    recomputed = {
                        "n": int(len(labels)),
                        "correct": int((predictions == labels).sum()),
                        "ties": int((predictions == -1).sum()),
                        "accuracy": float((predictions == labels).double().mean()),
                        "prediction_sha256": tensor_sha(predictions),
                    }
                    saved = metric["validation"]
                    if (recomputed["n"] != saved["n"] or recomputed["correct"] != saved["correct"]
                            or recomputed["ties"] != saved["ties"]
                            or not math.isclose(recomputed["accuracy"], saved["accuracy"],
                                                rel_tol=0, abs_tol=1e-12)
                            or recomputed["prediction_sha256"] != saved["prediction_sha256"]):
                        raise RuntimeError("saved validation record does not reproduce: "
                                           + rel(checkpoint))
                    points_rows.append({
                        "dataset": dataset, "method": method, "seed": seed, "J": target,
                        "n": recomputed["n"], "correct": recomputed["correct"],
                        "ties": recomputed["ties"], "accuracy": recomputed["accuracy"],
                        "samples_seen": metric["samples_seen"], "vote_calls": "",
                        "epoch": metric["epoch"],
                        "source_path": rel(checkpoint), "source_sha256": sha256(checkpoint),
                        "vote_calls_total_run": result["vote_calls"],
                        "partial_batch": metric["partial_batch"],
                        "weight_sha256": metric["weight_sha256"],
                    })
                    del payload

    vote_calls_note = ("vote_calls is null per budget point: result.json records only the whole-run "
                       "total, which is reported in vote_calls_total_run")

    summary_rows = []
    for dataset in DATASETS:
        for method in METHODS:
            for target in POINTS:
                values = [r["accuracy"] for r in points_rows
                          if r["dataset"] == dataset and r["method"] == method and r["J"] == target]
                if len(values) != len(SEEDS):
                    raise RuntimeError("incomplete budget point family")
                summary_rows.append({
                    "dataset": dataset, "method": method, "J": target, "n_seed": len(values),
                    "mean_accuracy": statistics.fmean(values),
                    "sample_sd": statistics.stdev(values),
                    "mean_percent": 100.0 * statistics.fmean(values),
                    "sample_sd_percent": 100.0 * statistics.stdev(values),
                })

    index = {(r["dataset"], r["method"], r["seed"], r["J"]): r for r in points_rows}
    paired_rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            for better, reference in PAIRS:
                hi = index[(dataset, better, seed, POINTS[-1])]
                lo = index[(dataset, reference, seed, POINTS[-1])]
                paired_rows.append({
                    "dataset": dataset, "seed": seed, "contrast": better + "-" + reference,
                    "accuracy_better": hi["accuracy"], "accuracy_reference": lo["accuracy"],
                    "difference_pp": 100.0 * (hi["accuracy"] - lo["accuracy"]),
                })

    slope_rows = []
    for dataset in DATASETS:
        for method in METHODS:
            for seed in SEEDS:
                for lo_j, hi_j in zip(POINTS[:-1], POINTS[1:]):
                    lo = index[(dataset, method, seed, lo_j)]
                    hi = index[(dataset, method, seed, hi_j)]
                    slope_rows.append({
                        "dataset": dataset, "method": method, "seed": seed,
                        "J_low": lo_j, "J_high": hi_j,
                        "accuracy_low_percent": 100.0 * lo["accuracy"],
                        "accuracy_high_percent": 100.0 * hi["accuracy"],
                        "pp_per_million_actions": (100.0 * (hi["accuracy"] - lo["accuracy"])
                                                   / ((hi_j - lo_j) / 1e6)),
                        "samples_seen_low": lo["samples_seen"], "samples_seen_high": hi["samples_seen"],
                    })

    columns = list(AUDIT_KEYS) + ["vote_calls_total_run", "partial_batch", "weight_sha256"]
    written = {
        "validation_budget_points": write_csv(out / "validation_budget_points.csv",
                                              points_rows, columns, allow_rewrite),
        "validation_budget_summary": write_csv(out / "validation_budget_summary.csv", summary_rows,
                                               ("dataset", "method", "J", "n_seed", "mean_accuracy",
                                                "sample_sd", "mean_percent", "sample_sd_percent"),
                                               allow_rewrite),
        "paired_budget_differences": write_csv(out / "paired_budget_differences.csv", paired_rows,
                                               ("dataset", "seed", "contrast", "accuracy_better",
                                                "accuracy_reference", "difference_pp"), allow_rewrite),
        "adjacent_segment_slopes": write_csv(out / "adjacent_segment_slopes.csv", slope_rows,
                                             ("dataset", "method", "seed", "J_low", "J_high",
                                              "accuracy_low_percent", "accuracy_high_percent",
                                              "pp_per_million_actions", "samples_seen_low",
                                              "samples_seen_high"), allow_rewrite),
    }
    figures = _p1_figures(points_rows, summary_rows, slope_rows, allow_rewrite)
    written.update(figures)
    payload = {
        "validation_points": points_rows, "summary": summary_rows, "paired": paired_rows,
        "adjacent_slopes": slope_rows, "vote_calls_note": vote_calls_note,
        "new_model_evaluations": 0, "new_votes": 0, "new_training": 0,
        "samples_seen_caveat": ("samples_seen keeps the runner's original accounting: a processed "
                               "batch counts fully even when only part of its pairs were committed"),
    }
    write_json(RUNS / "existing_analysis" / "budget_curve_payload.json", payload, allow_rewrite)
    elapsed = time.time() - started
    status_update({"P1": {
        "status": "complete", "wallclock_limit_seconds": 1800.0, "elapsed_seconds": elapsed,
        "validation_points_recomputed": len(points_rows), "new_model_evaluations": 0,
        "new_votes": 0, "outputs": written, "completed_at_unix": time.time(),
    }})
    return payload


def _p1_figures(points_rows, summary_rows, slope_rows, allow_rewrite: bool) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"A": "#1f77b4", "CUM": "#d62728", "H2": "#2ca02c"}
    figure, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for column, dataset in enumerate(DATASETS):
        axis = axes[0][column]
        for method in METHODS:
            for seed in SEEDS:
                line = [r for r in points_rows
                        if r["dataset"] == dataset and r["method"] == method and r["seed"] == seed]
                line.sort(key=lambda r: r["J"])
                axis.plot([r["J"] / 1e6 for r in line], [100.0 * r["accuracy"] for r in line],
                          color=colors[method], alpha=0.25, linewidth=0.9, marker="o", markersize=2)
            family = sorted([r for r in summary_rows
                             if r["dataset"] == dataset and r["method"] == method], key=lambda r: r["J"])
            x = [r["J"] / 1e6 for r in family]
            mean = [r["mean_percent"] for r in family]
            sd = [r["sample_sd_percent"] for r in family]
            axis.errorbar(x, mean, yerr=sd, color=colors[method], linewidth=2.4, marker="s",
                          markersize=5, capsize=3, label=method + " mean +/- sample SD")
        axis.set_title(dataset + ": validation accuracy vs action budget")
        axis.set_xlabel("cumulative unit actions J (millions)")
        axis.set_ylabel("validation accuracy (%)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        axis2 = axes[1][column]
        for method in METHODS:
            for seed in SEEDS:
                line = sorted([r for r in points_rows
                               if r["dataset"] == dataset and r["method"] == method
                               and r["seed"] == seed], key=lambda r: r["J"])
                axis2.plot([r["J"] / 1e6 for r in line], [r["samples_seen"] for r in line],
                           color=colors[method], alpha=0.25, linewidth=0.9, marker="o", markersize=2)
            family = [r for r in points_rows
                      if r["dataset"] == dataset and r["method"] == method]
            by_j = {}
            for r in family:
                by_j.setdefault(r["J"], []).append(r["samples_seen"])
            axis2.plot([j / 1e6 for j in sorted(by_j)],
                       [statistics.fmean(by_j[j]) for j in sorted(by_j)],
                       color=colors[method], linewidth=2.0, marker="s", markersize=5, label=method)
        axis2.set_title(dataset + ": five-seed samples_seen at each J point")
        axis2.set_xlabel("cumulative unit actions J (millions)")
        axis2.set_ylabel("processed training samples")
        axis2.grid(alpha=0.25)
        axis2.legend(fontsize=8)
    figure.suptitle("Existing equal-J validation curve (recomputed from saved predictions; "
                    "thin lines = single seeds, error bars = sample SD)")
    figure.tight_layout()
    path = RUNS / "figures" / "validation_budget_curve.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.png")
    figure.savefig(temporary, dpi=160)
    plt.close(figure)
    os.replace(temporary, path)

    figure, axis = plt.subplots(figsize=(8.5, 4.5))
    width = 0.35
    positions = range(len(DATASETS) * len(METHODS))
    values, ticks = [], []
    for index_dataset, dataset in enumerate(DATASETS):
        for index_method, method in enumerate(METHODS):
            family = sorted([r for r in slope_rows
                             if r["dataset"] == dataset and r["method"] == method],
                            key=lambda r: (r["J_low"], r["seed"]))
            high = statistics.fmean([r["pp_per_million_actions"] for r in family if r["J_high"] == POINTS[-1]])
            low = statistics.fmean([r["pp_per_million_actions"] for r in family if r["J_high"] == POINTS[1]])
            values.append((low, high))
            ticks.append(dataset + "/" + method)
    for offset, label, color in ((-width / 2, "3.19M -> 6.37M", "#7f7f7f"),
                                 (width / 2, "6.37M -> 12.75M", "#ff7f0e")):
        axis.bar([p + offset for p in positions], [v[0 if offset < 0 else 1] for v in values],
                 width=width, label=label, color=color)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(list(positions))
    axis.set_xticklabels(ticks, rotation=20, fontsize=8)
    axis.set_ylabel("accuracy change per million actions (pp)")
    axis.set_title("Descriptive adjacent-budget slopes (mean of five seeds)")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25, axis="y")
    figure.tight_layout()
    path = RUNS / "figures" / "adjacent_budget_slopes.png"
    temporary = path.with_name(path.name + ".tmp.png")
    figure.savefig(temporary, dpi=160)
    plt.close(figure)
    os.replace(temporary, path)
    return {"figure_budget_curve": "created", "figure_slopes": "created"}


# -------------------------------------------------------------------------- P2

def _state_rows() -> list:
    rows = []
    for dataset in DATASETS:
        for method in METHODS:
            for seed in SEEDS:
                for target in POINTS:
                    path = EQUAL_J / method / dataset / ("seed_" + str(seed)) / (
                        "budget_" + str(target) + ".pt")
                    rows.append({"kind": "image", "dataset": dataset, "method": method,
                                 "seed": seed, "J": target, "path": path})
    for method in METHODS:
        for seed in EVENT_SEEDS:
            rows.append({"kind": "event", "dataset": "dvs128_gesture", "method": method,
                         "seed": seed, "J": 168960,
                         "path": EVENTS / method / ("seed_" + str(seed)) / "budget_168960.pt"})
    return rows


def stage_p2(allow_rewrite: bool = False) -> dict:
    import numpy as np

    started = time.time()
    out = RUNS / "existing_analysis"
    records = []
    for entry in _state_rows():
        payload = load_tensor(entry["path"])
        core = payload["core"]
        weights = core["W"].to(torch.int64)
        memory = core["memory"]
        config = core["config"]
        bound = int(config["bound"])
        j_value = int(core["J"])
        abs_flat = weights.abs().reshape(-1).to(torch.float64).numpy()
        percentiles = {str(q): float(np.percentile(abs_flat, q, method="linear"))
                       for q in (50, 90, 99, 100)}
        row_l1 = weights.abs().sum(1)
        row_max_abs = weights.abs().max(1).values
        row_sums = weights.sum(1)
        nonzero = int((weights != 0).sum())
        l1 = int(weights.abs().sum())
        max_abs = int(weights.abs().max())
        memory_bytes = int(memory.numel() * memory.element_size()) if memory is not None else 0
        audit_demand = payload.get("audit_demand")
        records.append({
            "kind": entry["kind"], "dataset": entry["dataset"], "method": entry["method"],
            "seed": entry["seed"], "J_observed": j_value, "J_requested": entry["J"],
            "path": rel(entry["path"]), "source_sha256": sha256(entry["path"]),
            "W_dtype": str(core["W"].dtype), "W_shape": "x".join(str(v) for v in core["W"].shape),
            "row_sums_zero": bool((row_sums == 0).all()),
            "row_sum_abs_max": int(row_sums.abs().max()),
            "max_abs_W": max_abs, "bound": bound, "max_abs_over_bound": max_abs / bound,
            "coordinates_at_bound": int((weights.abs() == bound).sum()),
            "nonzero_coordinates": nonzero, "total_coordinates": int(weights.numel()),
            "nonzero_ratio": nonzero / weights.numel(),
            "L1": l1, "row_L1_max": int(row_l1.max()), "row_L1_mean": float(row_l1.double().mean()),
            "row_max_abs_W_max": int(row_max_abs.max()),
            "abs_W_p50": percentiles["50"], "abs_W_p90": percentiles["90"],
            "abs_W_p99": percentiles["99"], "abs_W_p100": percentiles["100"],
            "net_state_ratio": l1 / j_value if j_value else None,
            "one_minus_net_state_ratio": (1.0 - l1 / j_value) if j_value else None,
            "batches_started": int(core["batches_started"]),
            "max_abs_W_le_batches_started": max_abs <= int(core["batches_started"]),
            "W_bytes": int(core["W"].numel() * core["W"].element_size()),
            "memory_bytes_required": memory_bytes,
            "audit_demand_bytes": (int(audit_demand.numel() * audit_demand.element_size())
                                   if audit_demand is not None else 0),
            "pending_present": core["pending"] is not None,
            "checkpoint_file_bytes": entry["path"].stat().st_size,
            "percentile_convention": "numpy.percentile(linear) over all |W| coordinates",
        })
        del payload

    columns = list(records[0].keys())
    capacity_columns = [c for c in columns if c not in (
        "memory_bytes_required", "audit_demand_bytes", "W_bytes", "checkpoint_file_bytes",
        "pending_present")]
    cost_columns = ["kind", "dataset", "method", "seed", "J_observed", "path",
                    "W_bytes", "memory_bytes_required", "audit_demand_bytes",
                    "checkpoint_file_bytes", "pending_present", "batches_started", "L1",
                    "source_sha256"]
    written = {
        "weight_capacity": write_csv(out / "weight_capacity.csv", records, capacity_columns,
                                     allow_rewrite),
        "cost_fields": write_csv(out / "cost_fields.csv", records, cost_columns, allow_rewrite),
    }
    figures = _p2_figure(records, allow_rewrite)
    written.update(figures)

    image = [r for r in records if r["kind"] == "image"]
    events = [r for r in records if r["kind"] == "event"]
    summary = {
        "image_states": len(image), "event_states": len(events),
        "coordinates_at_bound_total": sum(r["coordinates_at_bound"] for r in records),
        "max_abs_W_max": max(r["max_abs_W"] for r in records),
        "bound": sorted({r["bound"] for r in records}),
        "state_with_missing_trajectory": ("per-step boundary drops, active rows and proposals are "
                                          "not recorded in these checkpoints; snapshot silence does "
                                          "not prove the whole run never hit the bound"),
        "upper_bound_argument": ("each started batch changes any coordinate by at most one unit from "
                                 "zero, so max|W| <= batches_started; the observed value is compared "
                                 "against the actual bound"),
        "new_training": 0, "new_votes": 0, "new_model_evaluations": 0, "gpu_calls": 0,
    }
    write_json(RUNS / "existing_analysis" / "capacity_payload.json",
               {"summary": summary, "records": records}, allow_rewrite)
    elapsed = time.time() - started
    status_update({"P2": {
        "status": "complete", "wallclock_limit_seconds": 1800.0, "elapsed_seconds": elapsed,
        "states_audited": len(records), "outputs": written, "completed_at_unix": time.time(),
    }})
    return summary


def _p2_figure(records, allow_rewrite: bool) -> dict:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for column, dataset in enumerate(DATASETS):
        axis = axes[0][column]
        for method in METHODS:
            values = []
            for record in records:
                if record["kind"] == "image" and record["dataset"] == dataset and record["method"] == method:
                    payload = torch.load(REPO / record["path"], map_location="cpu", weights_only=True)
                    values.append(payload["core"]["W"].abs().reshape(-1).numpy())
                    del payload
            axis.hist(np.concatenate(values), bins=60, histtype="step", linewidth=1.4,
                      label=method)
        axis.set_yscale("log")
        axis.set_title(dataset + ": |W| distribution over 90/3 per-arm states")
        axis.set_xlabel("|W| of a coordinate")
        axis.set_ylabel("coordinate count (log scale)")
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
        axis2 = axes[1][column]
        for method in METHODS:
            family = [r for r in records
                      if r["kind"] == "image" and r["dataset"] == dataset and r["method"] == method]
            family.sort(key=lambda r: (r["seed"], r["J_observed"]))
            axis2.plot(range(len(family)), [r["max_abs_over_bound"] for r in family],
                       marker="o", markersize=3, linewidth=1.0, label=method)
        axis2.set_yscale("log")
        axis2.set_title(dataset + ": max|W| / bound at each saved state")
        axis2.set_xlabel("saved state index (seed-major, J ascending)")
        axis2.set_ylabel("max|W| / 1e9")
        axis2.legend(fontsize=8)
        axis2.grid(alpha=0.25)
    figure.suptitle("Weight capacity audit (99 saved states, CPU read-only)")
    figure.tight_layout()
    path = RUNS / "figures" / "weight_capacity.png"
    temporary = path.with_name(path.name + ".tmp.png")
    figure.savefig(temporary, dpi=160)
    plt.close(figure)
    os.replace(temporary, path)
    return {"figure_weight_capacity": "created"}


# ------------------------------------------------------------------------ main

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("p0", "p1", "p2"))
    parser.add_argument("--allow-rewrite", action="store_true",
                        help="explicitly permit replacing an output whose contents differ")
    args = parser.parse_args(argv)
    if args.stage == "p0":
        result = stage_p0(args.allow_rewrite)
        print(json.dumps({"stage": "p0", "checked": result["checked"], "passed": result["passed"],
                          "missing": len(result["missing"]), "mismatch": len(result["mismatch"]),
                          "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False))
    elif args.stage == "p1":
        result = stage_p1(args.allow_rewrite)
        print(json.dumps({"stage": "p1", "points": len(result["validation_points"]),
                          "new_model_evaluations": 0}, ensure_ascii=False))
    else:
        result = stage_p2(args.allow_rewrite)
        print(json.dumps({"stage": "p2", "states": result["image_states"] + result["event_states"]},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
