"""CPU-only ±training-median step counterfactual for CIFAR10-DVS method A.

Uses a proved unit-step shadow trajectory, with explicit early-batch equivalence
checks. The original test split is never loaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

REPO = Path(__file__).resolve().parents[3]
for candidate in (REPO, REPO / "snn_cuda"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from snn_cuda.experiments.run_cifar10dvs_full import fit_arm
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, save_tensor, sha, stage_lock, tensor_sha, write_json,
)
from snn_cuda.experiments.run_publication_v22 import vote_batch
from snn_cuda.pairing import topk_pairs
from snn_cuda.tc_crp_core import TCCRPCore

FULL = REPO / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_full_20260925"
PRIOR = REPO / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_count_probe_20260926"
OUT = REPO / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_median_step_20260926"
SOURCE = "snn_cuda/snn_cuda/experiments/run_cifar10dvs_median_step.py"
DOC = "docs/budget_tracking_v1/cifar10dvs_median_step_protocol_20260926.md"
SEEDS = (101, 211, 307)
REFERENCE_J = 1_966_080
MAX_WALL_SECONDS = 600


def lower_median(x: torch.Tensor) -> int:
    if x.ndim != 2 or x.numel() == 0 or int(x.min()) < 0:
        raise ValueError("Expected a nonempty nonnegative integer feature matrix")
    hist = torch.bincount(x.reshape(-1).to(torch.int64))
    rank = (x.numel() - 1) // 2 + 1
    return int(torch.searchsorted(hist.cumsum(0), torch.tensor(rank)).item())


def frozen_inputs():
    first = load_tensor(FULL / "train.pt")
    ids = load_tensor(PRIOR / "indices.pt")
    train_ids, val_ids = ids["train"], ids["validation"]
    if len(train_ids) != 8100 or len(val_ids) != 900 or len(first["y"]) != 9000:
        raise RuntimeError("The prior internal train/validation split changed")
    return first, train_ids, val_ids


def freeze() -> dict:
    if (OUT / "protocol.json").exists():
        raise RuntimeError("Median-step protocol already frozen")
    first, train_ids, val_ids = frozen_inputs()
    m = lower_median(first["x"][train_ids])
    if m != 13 or lower_median(first["x"]) != m:
        raise RuntimeError("The intended training-set median is not 13")
    if not torch.equal(torch.bincount(first["y"][val_ids], minlength=10), torch.full((10,), 90)):
        raise RuntimeError("Expected a 90-per-class validation panel")
    reference = {}
    for seed in SEEDS:
        dest = PRIOR / "first" / f"seed_{seed}"
        state = load_tensor(dest / f"budget_{REFERENCE_J}.pt")
        if (state["core"]["J"] != REFERENCE_J or state["method"] != "A" or
                state["seed"] != seed):
            raise RuntimeError("The previously frozen A checkpoint is incomplete")
        reference[str(seed)] = dict(
            checkpoint_sha256=sha(dest / f"budget_{REFERENCE_J}.pt"),
            validation_sha256=sha(dest / f"validation_{REFERENCE_J}.json"),
            predictions_sha256=sha(dest / f"validation_{REFERENCE_J}_predictions.pt"),
        )
    shadow_j = 2 * (REFERENCE_J // (2 * m))
    result = dict(
        schema="cifar10dvs-median-step-v1", authorization="User: 成对 ±1 更新改成数据集+-中位数更新，试试看; clarified: original first-event input and one global median",
        method="A", input="frozen 2048-dimensional first-event latency", classes=10,
        train_rows=8100, validation_rows=900, test_rows_loaded=0,
        seeds=list(SEEDS), step=m, median_definition="lower median of all 8100x2048 training features",
        original_unit_J=REFERENCE_J, equal_pairs_count=REFERENCE_J // 2,
        equal_pairs_absolute_change=m * REFERENCE_J,
        equal_absolute_shadow_unit_J=shadow_j,
        equal_absolute_pair_count=shadow_j // 2,
        equal_absolute_actual_change=m * shadow_j,
        max_wall_seconds=MAX_WALL_SECONDS, execution="CPU only",
        source_train_sha256=sha(FULL / "train.pt"), indices_sha256=sha(PRIOR / "indices.pt"),
        prior_protocol_sha256=sha(PRIOR / "protocol.json"),
        reference=reference,
        source_sha256={SOURCE: sha(REPO / SOURCE), DOC: sha(REPO / DOC),
                       "snn_cuda/snn_cuda/tc_crp_core.py": sha(REPO / "snn_cuda/snn_cuda/tc_crp_core.py"),
                       "snn_cuda/snn_cuda/pairing.py": sha(REPO / "snn_cuda/snn_cuda/pairing.py"),
                       "snn_cuda/snn_cuda/experiments/run_publication_v22.py": sha(REPO / "snn_cuda/snn_cuda/experiments/run_publication_v22.py"),
                       "snn_cuda/snn_cuda/experiments/run_cifar10dvs_full.py": sha(REPO / "snn_cuda/snn_cuda/experiments/run_cifar10dvs_full.py")},
        note="±13 violates the original unit-amplitude action constraint; no paper-claim replacement",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protocol.json", result)
    return result


def explicit_prefix_check(x: torch.Tensor, y: torch.Tensor, m: int) -> dict:
    """Compare a real ±m update with a unit shadow over three actual train batches."""
    generator = torch.Generator().manual_seed(SEEDS[0])
    perm = torch.randperm(len(y), generator=generator)
    shadow = TCCRPCore("A", 10, x.shape[1], 128, 10**9)
    scaled = torch.zeros_like(shadow.W)
    checked_pairs = 0
    for batch in range(3):
        ids = perm[batch * 128:(batch + 1) * 128]
        vs = vote_batch(x[ids], y[ids], shadow.W, margin=1)[0].cpu()
        vm = vote_batch(x[ids], y[ids], scaled, margin=1)[0].cpu()
        if not torch.equal(vs, vm):
            raise ArithmeticError("The explicit ±median vote differs from the unit shadow")
        shadow.begin_batch(vs)
        selected = [] if shadow.pending is None else [tuple(row) for row in shadow.pending["pairs"].tolist()]
        explicit = []
        for c in (vm != 0).any(1).nonzero().flatten().tolist():
            plus, minus = topk_pairs(vm[c], scaled[c], 10**9, 128)
            explicit.extend((c, p, q) for p, q in zip(plus.tolist(), minus.tolist()))
        if selected != explicit:
            raise ArithmeticError("The explicit ±median selected different pairs")
        for c, p, q in explicit:
            scaled[c, p] += m
            scaled[c, q] -= m
        shadow.advance(shadow.J + 2 * len(selected))
        if not torch.equal(scaled, m * shadow.W):
            raise ArithmeticError("The explicit ±median weights differ from the scaled shadow")
        checked_pairs += len(selected)
    return dict(checked_batches=3, checked_pairs=checked_pairs,
                explicit_equals_scaled_shadow=True)


def checked_scaled_weights(unit_core: dict, m: int) -> torch.Tensor:
    core = TCCRPCore.from_state_dict(unit_core)
    w = core.W.to(torch.int64) * m
    if (int(w.abs().max()) >= 10**9 or int(w.abs().max()) > torch.iinfo(torch.int32).max or
            bool((w.sum(1) != 0).any()) or 2048 * 1024 * int(w.abs().max()) >= 2**53):
        raise ArithmeticError("Bound or exact-score premise failed")
    return w.to(torch.int32)


def run() -> dict:
    protocol = read_json(OUT / "protocol.json")
    if sha(REPO / SOURCE) != protocol["source_sha256"][SOURCE] or sha(REPO / DOC) != protocol["source_sha256"][DOC]:
        raise RuntimeError("Frozen runner or protocol prose changed")
    if (sha(FULL / "train.pt") != protocol["source_train_sha256"] or
            sha(PRIOR / "indices.pt") != protocol["indices_sha256"]):
        raise RuntimeError("Frozen input or split changed")
    for seed in SEEDS:
        dest = PRIOR / "first" / f"seed_{seed}"
        expected = protocol["reference"][str(seed)]
        for name, key in ((f"budget_{REFERENCE_J}.pt", "checkpoint_sha256"),
                          (f"validation_{REFERENCE_J}.json", "validation_sha256"),
                          (f"validation_{REFERENCE_J}_predictions.pt", "predictions_sha256")):
            if sha(dest / name) != expected[key]:
                raise RuntimeError("Frozen reference artifact changed")
    with stage_lock(OUT / "stage.lock"):
        ledger_path = OUT / "ledger.json"
        if ledger_path.exists():
            raise RuntimeError("Median-step stage has already started")
        started = time.time()
        deadline = started + protocol["max_wall_seconds"]
        ledger = dict(status="running", started_at_unix=started, cells={}, validation={})
        write_json(ledger_path, ledger)
        try:
            torch.set_num_threads(1)
            first, train_ids, val_ids = frozen_inputs()
            x, y = first["x"], first["y"]
            m = protocol["step"]
            if lower_median(x[train_ids]) != m:
                raise RuntimeError("Training median changed")
            ledger["explicit_prefix_check"] = explicit_prefix_check(x[train_ids], y[train_ids], m)
            write_json(ledger_path, ledger)
            config = dict(classes=10, dim=2048, k=128, bound=10**9, batch=128,
                          epochs_max=20, points=[protocol["equal_absolute_shadow_unit_J"]])
            protocol_hash = sha(OUT / "protocol.json")
            for seed in SEEDS:
                key = f"unit_shadow/seed_{seed}"
                state = fit_arm("A", seed, x[train_ids], y[train_ids], config,
                                OUT / key, protocol_hash, deadline)
                cell = dict(status=state["status"], unit_shadow_J=state["core"]["J"],
                            median_absolute_change=m * state["core"]["J"],
                            epochs=state["epochs"], samples_seen=state["samples_seen"],
                            elapsed_seconds=state["elapsed_seconds"])
                if cell["status"] != "complete" or cell["unit_shadow_J"] != config["points"][0]:
                    raise RuntimeError("Shadow fit missed its fixed endpoint")
                write_json(OUT / key / "result.json", cell)
                ledger["cells"][key] = cell
                write_json(ledger_path, ledger)
                print(json.dumps(dict(cell=key, **cell)), flush=True)
            ledger["all_fitting_finished_at_unix"] = time.time()
            write_json(ledger_path, ledger)
            for seed in SEEDS:
                if time.time() >= deadline:
                    raise TimeoutError("Median-step validation deadline expired")
                reference = PRIOR / "first" / f"seed_{seed}"
                original_state = load_tensor(reference / f"budget_{REFERENCE_J}.pt")
                baseline_saved = load_tensor(reference / f"validation_{REFERENCE_J}_predictions.pt")
                equal_pairs_w = checked_scaled_weights(original_state["core"], m)
                metrics, pred = evaluate(x[val_ids], y[val_ids], equal_pairs_w)
                if not torch.equal(pred, baseline_saved["predictions"]):
                    raise ArithmeticError("Equal-pair ±median predictions differ from frozen A")
                save_tensor(OUT / f"seed_{seed}" / "equal_pairs_predictions.pt",
                            dict(predictions=pred, labels=y[val_ids], row_ids=val_ids))
                write_json(OUT / f"seed_{seed}" / "equal_pairs.json",
                           dict(metrics=metrics, max_abs_weight=int(equal_pairs_w.abs().max()),
                                pair_count=protocol["equal_pairs_count"],
                                absolute_change=protocol["equal_pairs_absolute_change"],
                                reference_checkpoint_sha256=sha(reference / f"budget_{REFERENCE_J}.pt"),
                                protocol_sha256=protocol_hash))
                shadow_path = OUT / "unit_shadow" / f"seed_{seed}" / f"budget_{config['points'][0]}.pt"
                shadow_state = load_tensor(shadow_path)
                equal_abs_w = checked_scaled_weights(shadow_state["core"], m)
                metrics_abs, pred_abs = evaluate(x[val_ids], y[val_ids], equal_abs_w)
                save_tensor(OUT / f"seed_{seed}" / "equal_absolute_predictions.pt",
                            dict(predictions=pred_abs, labels=y[val_ids], row_ids=val_ids))
                write_json(OUT / f"seed_{seed}" / "equal_absolute.json",
                           dict(metrics=metrics_abs, max_abs_weight=int(equal_abs_w.abs().max()),
                                pair_count=protocol["equal_absolute_pair_count"],
                                absolute_change=protocol["equal_absolute_actual_change"],
                                shadow_checkpoint_sha256=sha(shadow_path),
                                protocol_sha256=protocol_hash))
                ledger["validation"][str(seed)] = dict(equal_pairs=metrics["accuracy"],
                                                        equal_absolute=metrics_abs["accuracy"])
                write_json(ledger_path, ledger)
                print(json.dumps(dict(seed=seed, equal_pairs=metrics["accuracy"],
                                      equal_absolute=metrics_abs["accuracy"])), flush=True)
            summary = summarize()
            ledger["status"] = "complete"
            return summary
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
    rows = {}
    for seed in SEEDS:
        dest = OUT / f"seed_{seed}"
        ref = read_json(PRIOR / "first" / f"seed_{seed}" / f"validation_{REFERENCE_J}.json")
        row = dict(baseline_accuracy=ref["metrics"]["accuracy"])
        for label in ("equal_pairs", "equal_absolute"):
            receipt = read_json(dest / f"{label}.json")
            saved = load_tensor(dest / f"{label}_predictions.pt")
            if (receipt["protocol_sha256"] != protocol_hash or
                    receipt["metrics"]["prediction_sha256"] != tensor_sha(saved["predictions"]) or
                    receipt["metrics"]["correct"] != int((saved["predictions"] == saved["labels"]).sum()) or
                    len(saved["labels"]) != 900):
                raise ArithmeticError("Saved median-step validation audit failed")
            row[label] = receipt["metrics"]["accuracy"]
            row[label + "_correct"] = receipt["metrics"]["correct"]
        rows[str(seed)] = row
    result = dict(schema=protocol["schema"], complete=True, validation_only=True,
                  protocol_sha256=protocol_hash, step=protocol["step"], rows=rows,
                  equal_pair_exact_prediction_match=all(rows[str(s)]["equal_pairs"] == rows[str(s)]["baseline_accuracy"] for s in SEEDS),
                  mean_baseline=sum(rows[str(s)]["baseline_accuracy"] for s in SEEDS) / len(SEEDS),
                  mean_equal_absolute=sum(rows[str(s)]["equal_absolute"] for s in SEEDS) / len(SEEDS),
                  note="Amplitude counterfactual; not an admissible unit-step TC-CRP method")
    write_json(OUT / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "summarize"))
    print(json.dumps(globals()[parser.parse_args().mode](), ensure_ascii=False), flush=True)
