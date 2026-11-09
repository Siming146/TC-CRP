"""CPU-only, train/validation comparison of frozen A on first-event vs full-clip counts.

Never loads the original CIFAR10-DVS test split. Run prepare, freeze, run in order.
The historical full ten-class experiment and the learning core are untouched.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
for candidate in (REPO, REPO / "snn_cuda"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from snn_cuda.cifar10dvs_first_spike import DIM, GRID, PLANE, POOL, load_aedat2
from snn_cuda.experiments.run_cifar10dvs_full import fit_arm
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, save_tensor, sha, stage_lock, tensor_sha, write_json,
)
from snn_cuda.tc_crp_core import TCCRPCore

FULL = REPO / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_full_20260925"
OUT = REPO / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_count_probe_20260926"
RAW = REPO / "data/CIFAR10DVS/raw"
SEEDS = (101, 211, 307)
ENCODERS = ("first", "count")
SPLIT_SEED = 20260926
K = 128
BATCH = 128
BOUND = 10**9
EPOCHS_MAX = 20
PREPARE_LIMIT = 1800
RUN_LIMIT = 600
PROTOCOL_DOC = "docs/budget_tracking_v1/cifar10dvs_count_probe_protocol_20260926.md"
SOURCE = "snn_cuda/snn_cuda/experiments/run_cifar10dvs_count_probe.py"


def count_clip(path: Path) -> tuple[np.ndarray, int, int, int]:
    t, x, y, p = load_aedat2(path)
    index = p * PLANE + (y // POOL) * GRID + x // POOL
    raw = np.bincount(index, minlength=DIM)
    if raw.shape != (DIM,) or int(raw.sum()) != len(t):
        raise ArithmeticError("Event-count pooling lost an event")
    clipped = np.minimum(raw, 1024).astype(np.int32)
    return clipped, len(t), int(raw.max()), int((raw > 1024).sum())


def check_count_encoder() -> None:
    # Small independent structural check: each polarity and 4x4 cell is distinct.
    p = np.array([0, 0, 0, 1], dtype=np.int64)
    x = np.array([0, 3, 4, 0], dtype=np.int64)
    y = np.array([0, 3, 0, 0], dtype=np.int64)
    index = p * PLANE + (y // POOL) * GRID + x // POOL
    got = np.bincount(index, minlength=DIM)
    if (int(got[0]), int(got[1]), int(got[PLANE]), int(got.sum())) != (2, 1, 1, 4):
        raise AssertionError("Count encoder structural check failed")


def prepare() -> dict:
    if any((OUT / p).exists() for p in ("count.pt", "indices.pt", "data_manifest.json", "protocol.json")):
        raise RuntimeError("Preparation already exists; never overwrite it")
    check_count_encoder()
    started = time.time()
    baseline_path = FULL / "train.pt"
    baseline = load_tensor(baseline_path)
    names, y = baseline["clip_names"], baseline["y"]
    if len(names) != 9000 or tuple(baseline["x"].shape) != (9000, DIM):
        raise ValueError("Historical training cache is not the frozen 9000x2048 set")
    rows = []
    totals = []
    raw_max = 0
    clipped_cells = 0
    for i, name in enumerate(names):
        if time.time() - started > PREPARE_LIMIT:
            raise TimeoutError("Count preparation exceeded its frozen limit")
        cls, filename = Path(name).parts
        path = RAW / cls / filename
        if not path.is_file() or cls != baseline["classes"][int(y[i])]:
            raise RuntimeError("Raw record identity or label mismatch: " + name)
        row, total, maximum, clipped = count_clip(path)
        rows.append(row)
        totals.append(total)
        raw_max = max(raw_max, maximum)
        clipped_cells += clipped
    x = torch.from_numpy(np.stack(rows))
    if x.dtype != torch.int32 or tuple(x.shape) != (9000, DIM):
        raise ArithmeticError("Invalid full-clip count cache")
    OUT.mkdir(parents=True, exist_ok=True)
    save_tensor(OUT / "count.pt", dict(x=x, y=y, clip_names=names, classes=baseline["classes"]))

    rng = torch.Generator().manual_seed(SPLIT_SEED)
    train_ids, val_ids = [], []
    for c in range(10):
        ids = (y == c).nonzero().flatten()
        if len(ids) != 900:
            raise ValueError("Expected exactly 900 historical train rows per class")
        perm = ids[torch.randperm(900, generator=rng)]
        val_ids.extend(perm[:90].tolist())
        train_ids.extend(perm[90:].tolist())
    train_ids = torch.tensor(sorted(train_ids), dtype=torch.int64)
    val_ids = torch.tensor(sorted(val_ids), dtype=torch.int64)
    if len(train_ids) != 8100 or len(val_ids) != 900 or len(set(train_ids.tolist()) & set(val_ids.tolist())):
        raise ArithmeticError("The frozen internal split is invalid")
    save_tensor(OUT / "indices.pt", dict(train=train_ids, validation=val_ids, seed=SPLIT_SEED))
    manifest = dict(
        schema="cifar10dvs-count-probe-data-v1", source_train_sha256=sha(baseline_path),
        count_sha256=sha(OUT / "count.pt"), indices_sha256=sha(OUT / "indices.pt"),
        original_train_rows=9000, fit_rows=8100, validation_rows=900,
        classes=baseline["classes"], per_class_fit=810, per_class_validation=90,
        count_rule="all events per full clip in each 4x4x2 cell, clipped to 1024",
        count_raw_max=raw_max, count_clipped_cell_fraction=clipped_cells / x.numel(),
        median_events_per_full_clip=float(np.median(totals)),
        prepare_seconds=time.time() - started,
    )
    write_json(OUT / "data_manifest.json", manifest)
    return manifest


def freeze() -> dict:
    if (OUT / "protocol.json").exists():
        raise RuntimeError("Protocol is already frozen")
    manifest = read_json(OUT / "data_manifest.json")
    for filename, expected in (("count.pt", manifest["count_sha256"]),
                               ("indices.pt", manifest["indices_sha256"])):
        if sha(OUT / filename) != expected:
            raise RuntimeError("Prepared cache changed: " + filename)
    if sha(FULL / "train.pt") != manifest["source_train_sha256"]:
        raise RuntimeError("Historical first-event cache changed")
    capacity = 2 * K * 10 * math.ceil(8100 / BATCH)
    protocol = dict(
        schema="cifar10dvs-count-probe-v1", authorization="User: 做来试试看",
        purpose="A-only development validation of full-clip event counts vs frozen first event",
        encoders=list(ENCODERS), method="A", seeds=list(SEEDS), split_seed=SPLIT_SEED,
        train_rows=8100, validation_rows=900, test_rows_loaded=0,
        classes=10, dim=DIM, k=K, batch=BATCH, bound=BOUND, margin=1,
        epochs_max=EPOCHS_MAX, capacity_per_epoch=capacity,
        points=[capacity * m for m in (3, 6, 12)],
        primary="paired count minus first validation accuracy at largest fixed J",
        secondary="validation curves at all three predeclared J points",
        evaluation_rule="fit all six cells first; then validation only; no original test access",
        execution="CPU only", max_prepare_seconds=PREPARE_LIMIT,
        max_run_seconds=RUN_LIMIT, data_manifest_sha256=sha(OUT / "data_manifest.json"),
        source_sha256={SOURCE: sha(REPO / SOURCE), PROTOCOL_DOC: sha(REPO / PROTOCOL_DOC),
                       "snn_cuda/snn_cuda/tc_crp_core.py": sha(REPO / "snn_cuda/snn_cuda/tc_crp_core.py"),
                       "snn_cuda/snn_cuda/pairing.py": sha(REPO / "snn_cuda/snn_cuda/pairing.py"),
                       "snn_cuda/snn_cuda/experiments/run_publication_v22.py": sha(REPO / "snn_cuda/snn_cuda/experiments/run_publication_v22.py")},
    )
    write_json(OUT / "protocol.json", protocol)
    return protocol


def run() -> dict:
    protocol = read_json(OUT / "protocol.json")
    if protocol["source_sha256"][SOURCE] != sha(REPO / SOURCE):
        raise RuntimeError("Frozen runner changed")
    if protocol["data_manifest_sha256"] != sha(OUT / "data_manifest.json"):
        raise RuntimeError("Frozen data manifest changed")
    with stage_lock(OUT / "stage.lock"):
        ledger_path = OUT / "ledger.json"
        if ledger_path.exists():
            raise RuntimeError("This stage has already started")
        started = time.time()
        deadline = started + RUN_LIMIT
        ledger = dict(status="running", started_at_unix=started, cells={}, validation={})
        write_json(ledger_path, ledger)
        try:
            torch.set_num_threads(1)
            first = load_tensor(FULL / "train.pt")
            count = load_tensor(OUT / "count.pt")
            ids = load_tensor(OUT / "indices.pt")
            if (first["clip_names"] != count["clip_names"] or
                    not torch.equal(first["y"], count["y"])):
                raise RuntimeError("First-event/count identities differ")
            fit_ids, val_ids = ids["train"], ids["validation"]
            tensors = {"first": first["x"], "count": count["x"]}
            labels = first["y"]
            config = dict(classes=10, dim=DIM, k=K, bound=BOUND, batch=BATCH,
                          epochs_max=EPOCHS_MAX, points=protocol["points"])
            protocol_hash = sha(OUT / "protocol.json")
            for seed in SEEDS:
                for encoder in ENCODERS:
                    key = f"{encoder}/seed_{seed}"
                    state = fit_arm("A", seed, tensors[encoder][fit_ids], labels[fit_ids],
                                    config, OUT / key, protocol_hash, deadline)
                    cell = dict(status=state["status"], J=state["core"]["J"],
                                epochs=state["epochs"], samples_seen=state["samples_seen"],
                                vote_calls=state["vote_calls"],
                                elapsed_seconds=state["elapsed_seconds"],
                                order_hashes=state["order_hashes"])
                    if cell["status"] != "complete" or cell["J"] != protocol["points"][-1]:
                        raise RuntimeError("Training cell did not reach its frozen endpoint: " + key)
                    write_json(OUT / key / "result.json", cell)
                    ledger["cells"][key] = cell
                    write_json(ledger_path, ledger)
                    print(json.dumps(dict(cell=key, J=cell["J"], epochs=cell["epochs"])), flush=True)
                if ledger["cells"][f"first/seed_{seed}"]["order_hashes"] != ledger["cells"][f"count/seed_{seed}"]["order_hashes"]:
                    raise ArithmeticError("Paired input encoders saw different training orders")
            ledger["all_fitting_finished_at_unix"] = time.time()
            write_json(ledger_path, ledger)
            for seed in SEEDS:
                for encoder in ENCODERS:
                    key = f"{encoder}/seed_{seed}"
                    for point in protocol["points"]:
                        if time.time() >= deadline:
                            raise TimeoutError("Validation window expired")
                        checkpoint = OUT / key / f"budget_{point}.pt"
                        state = load_tensor(checkpoint)
                        core = TCCRPCore.from_state_dict(state["core"])
                        if core.J != point:
                            raise ArithmeticError("Checkpoint has wrong action count")
                        metrics, predictions = evaluate(tensors[encoder][val_ids], labels[val_ids], core.W)
                        record = dict(metrics=metrics, checkpoint_sha256=sha(checkpoint),
                                      protocol_sha256=protocol_hash, point=point)
                        save_tensor(OUT / key / f"validation_{point}_predictions.pt",
                                    dict(predictions=predictions, labels=labels[val_ids], row_ids=val_ids))
                        write_json(OUT / key / f"validation_{point}.json", record)
                        ledger["validation"][f"{key}/J_{point}"] = metrics["accuracy"]
                        write_json(ledger_path, ledger)
                        print(json.dumps(dict(validation=key, J=point,
                                              accuracy=metrics["accuracy"])), flush=True)
            ledger["status"] = "complete"
            result = summarize()
            return result
        except Exception as exc:
            ledger["status"] = "failed"
            ledger["failure"] = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            ledger["elapsed_window_seconds"] = time.time() - started
            write_json(ledger_path, ledger)


def summarize() -> dict:
    protocol = read_json(OUT / "protocol.json")
    protocol_hash = sha(OUT / "protocol.json")
    values = {}
    for encoder in ENCODERS:
        values[encoder] = {}
        for seed in SEEDS:
            cell = {}
            for point in protocol["points"]:
                root = OUT / encoder / f"seed_{seed}"
                record = read_json(root / f"validation_{point}.json")
                saved = load_tensor(root / f"validation_{point}_predictions.pt")
                if (record["protocol_sha256"] != protocol_hash or
                        record["checkpoint_sha256"] != sha(root / f"budget_{point}.pt") or
                        record["metrics"]["prediction_sha256"] != tensor_sha(saved["predictions"]) or
                        record["metrics"]["correct"] != int((saved["predictions"] == saved["labels"]).sum()) or
                        len(saved["labels"]) != 900):
                    raise ArithmeticError("Saved validation audit failed")
                cell[str(point)] = record["metrics"]
            values[encoder][str(seed)] = cell
    target = str(protocol["points"][-1])
    differences = [values["count"][str(s)][target]["accuracy"] -
                   values["first"][str(s)][target]["accuracy"] for s in SEEDS]
    summary = dict(schema=protocol["schema"], complete=True, protocol_sha256=protocol_hash,
                   validation_only=True, values=values, primary_J=protocol["points"][-1],
                   paired_count_minus_first=differences,
                   paired_mean=sum(differences) / len(differences),
                   note="Three training-order seeds, one fixed internal validation split; descriptive only")
    write_json(OUT / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "freeze", "run", "summarize"))
    mode = parser.parse_args().mode
    print(json.dumps(globals()[mode](), ensure_ascii=False), flush=True)
