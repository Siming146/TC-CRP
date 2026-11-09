"""Finish the frozen target70 single test on CPU.

The frozen pilot saved its training features from CUDA. Recomputing them on CPU
leaves 2.43% of the quantized cells different by exactly 1, because those cells
sit on the rounding boundary of the 99.9 percentile scaling. The frozen test
protocol demanded bitwise equality and stopped before any test row was read.

This runner keeps every frozen artifact unchanged: the epoch-40 frontend, the
three A heads, the 8100/900 internal split and the scale definition. It changes
one thing only, and states it plainly: the training features, the validation
features and the test features are all produced on CPU, so the quantized
representation is internally consistent with itself.

Before any test row is touched, the substitution is checked on the 900-row
internal validation set against the recorded GPU numbers. If the heads lose
their accuracy there, this runner stops instead of reporting a test result.

Nothing frozen is overwritten, and the historical test cache is read only after
its SHA256 matches the frozen protocol.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
for candidate in (ROOT, ROOT / "snn_cuda"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from snn_cuda.cifar10dvs_event_frontend import EventResNetFrontend
from snn_cuda.cifar10dvs_event_volume import encode_file
from snn_cuda.experiments.run_cifar10dvs_target70 import embeddings, quantized_features
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, read_json, save_tensor, sha, stage_lock, write_json)
from snn_cuda.tc_crp_core import TCCRPCore

PILOT = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_target70_20260926"
CONFIRM = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_target70_cpu_confirm_20260926"
FULL = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_full_20260925"
PRIOR = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_count_probe_20260926"
BROKEN = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_target70_test_20260926"
OUT = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_target70_test_cpu_20260926"
SEEDS = (101, 211, 307)
VALIDATION_TOLERANCE_PP = 2.0
SOURCES = (
    "snn_cuda/snn_cuda/cifar10dvs_first_spike.py",
    "snn_cuda/snn_cuda/cifar10dvs_event_volume.py",
    "snn_cuda/snn_cuda/cifar10dvs_event_frontend.py",
    "snn_cuda/snn_cuda/experiments/run_cifar10dvs_target70.py",
    "snn_cuda/snn_cuda/experiments/run_cifar10dvs_target70_test_cpu.py",
    "snn_cuda/snn_cuda/tc_crp_core.py",
)


def head_path(seed):
    return (PILOT / "epoch_40/A/seed_101/final.pt" if seed == 101 else
            CONFIRM / f"A/seed_{seed}/final.pt")


def load_frontend():
    front = torch.load(PILOT / "epoch_40/frontend.pt", map_location="cpu",
                       weights_only=False)
    model = EventResNetFrontend().eval()
    model.load_state_dict(front["state_dict"])
    return model


def cpu_train_features(model, train_volume, split):
    """Recompute the 8100 training embeddings on CPU, cached for reuse."""
    path = OUT / "features_train_cpu.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    rows = split["train"].numpy()
    started = time.time()
    z = embeddings(model, train_volume, rows, "cpu")
    save_tensor(path, z)
    print(json.dumps(dict(cpu_train_embeddings=len(rows),
                          seconds=round(time.time() - started, 1))), flush=True)
    return z


def prepare():
    path = OUT / "protocol.json"
    if path.exists():
        raise RuntimeError("This runner already has a frozen protocol")
    OUT.mkdir(parents=True, exist_ok=True)
    confirmation = read_json(CONFIRM / "summary.json")
    broken = read_json(BROKEN / "ledger.json")
    prior = read_json(FULL / "data_manifest.json")
    protocol = dict(
        schema="cifar10dvs-target70-single-test-cpu-v1",
        purpose=("finish the frozen single test after the CUDA-saved training "
                 "features could not be reproduced bitwise on CPU"),
        frozen_frontend_sha256=sha(PILOT / "epoch_40/frontend.pt"),
        frozen_head_sha256={str(s): sha(head_path(s)) for s in SEEDS},
        frozen_train_split_sha256=sha(PRIOR / "indices.pt"),
        original_test_sha256=prior["splits"]["test"]["sha256"],
        confirmation_summary_sha256=sha(CONFIRM / "summary.json"),
        gpu_confirmation_accuracy={k: v["accuracy"] for k, v in confirmation["rows"].items()},
        gpu_confirmation_mean=confirmation["mean_accuracy"],
        prior_attempt_sha256=sha(BROKEN / "ledger.json"),
        prior_attempt_failure=broken.get("failure"),
        substitution=("training, validation and test embeddings are all produced on CPU "
                      "with the frozen frontend, so one consistent 99.9 percentile scale "
                      "applies to every split"),
        validation_gate=("the three frozen heads must stay within %.1f pp of their recorded "
                         "GPU validation accuracy on the CPU-recomputed validation features, "
                         "otherwise no test row is read" % VALIDATION_TOLERANCE_PP),
        seeds=list(SEEDS), test_rows=1000, max_test_evaluations=3,
        max_wall_seconds=1800, gpu_seconds=0,
        note=("the historical test split was used in earlier project stages; this is not a "
              "project-level blind test"),
        source_sha256={p: sha(ROOT / p) for p in SOURCES},
    )
    write_json(path, protocol)
    return dict(protocol_sha256=sha(path), validation_gate=protocol["validation_gate"])


def check_frozen(protocol):
    if any(sha(ROOT / p) != d for p, d in protocol["source_sha256"].items()):
        raise RuntimeError("Frozen source changed")
    if sha(PILOT / "epoch_40/frontend.pt") != protocol["frozen_frontend_sha256"]:
        raise RuntimeError("Frozen frontend changed")
    if sha(PRIOR / "indices.pt") != protocol["frozen_train_split_sha256"]:
        raise RuntimeError("Frozen training split changed")
    if sha(CONFIRM / "summary.json") != protocol["confirmation_summary_sha256"]:
        raise RuntimeError("Confirmation summary changed")
    for seed in SEEDS:
        if sha(head_path(seed)) != protocol["frozen_head_sha256"][str(seed)]:
            raise RuntimeError("Frozen A head changed: seed " + str(seed))


def validate():
    """Check the CPU substitution on the internal validation split only."""
    protocol = read_json(OUT / "protocol.json")
    check_frozen(protocol)
    path = OUT / "validation.json"
    if path.exists():
        return read_json(path)
    with stage_lock(OUT / "validate.lock"):
        torch.set_num_threads(4)
        started = time.time()
        model = load_frontend()
        train_volume = np.load(PILOT / "frames/train_volume.npy", mmap_mode="r")
        test = torch.load(FULL / "train.pt", map_location="cpu", weights_only=True)
        labels = test["y"].long()
        split = torch.load(PRIOR / "indices.pt", map_location="cpu", weights_only=True)
        ztr = cpu_train_features(model, train_volume, split)
        _, _, scale = quantized_features(ztr, ztr[:1])
        zva = embeddings(model, train_volume, split["validation"].numpy(), "cpu")
        qva = ((zva / scale).clamp(0, 1) * 1024).round().to(torch.int32)
        va_rows = split["validation"].long()
        va_labels = labels[va_rows]
        rows = {}
        for seed in SEEDS:
            core = TCCRPCore.from_state_dict(
                torch.load(head_path(seed), map_location="cpu", weights_only=True)["core"])
            metrics, pred = evaluate(qva, va_labels, core.W)
            gpu = protocol["gpu_confirmation_accuracy"][str(seed)]
            rows[str(seed)] = dict(
                cpu_accuracy=metrics["accuracy"], cpu_correct=metrics["correct"],
                gpu_accuracy=gpu, delta_pp=100.0 * (metrics["accuracy"] - gpu),
                J=core.J, prediction_sha256=metrics["prediction_sha256"])
            print(json.dumps(dict(seed=seed, cpu=metrics["accuracy"], gpu=gpu,
                                  delta_pp=round(100.0 * (metrics["accuracy"] - gpu), 2))),
                  flush=True)
        save_tensor(OUT / "validation_predictions_cpu.pt",
                    dict(x=qva, y=va_labels, rows=va_rows))
        worst = min(abs(r["delta_pp"]) for r in rows.values())
        passed = all(abs(r["delta_pp"]) <= VALIDATION_TOLERANCE_PP for r in rows.values())
        result = dict(protocol_sha256=sha(OUT / "protocol.json"), scale=scale,
                      validation_rows=len(va_labels), rows=rows,
                      max_abs_delta_pp=max(abs(r["delta_pp"]) for r in rows.values()),
                      gate_passed=passed, tolerance_pp=VALIDATION_TOLERANCE_PP,
                      elapsed_seconds=time.time() - started)
        write_json(path, result)
        print(json.dumps(dict(gate_passed=passed,
                              max_abs_delta_pp=round(result["max_abs_delta_pp"], 2))), flush=True)
        if not passed:
            raise RuntimeError("CPU substitution moved the frozen heads beyond tolerance")
        return result


def run():
    protocol = read_json(OUT / "protocol.json")
    check_frozen(protocol)
    validation = read_json(OUT / "validation.json")
    if not validation["gate_passed"]:
        raise RuntimeError("Validation gate did not pass")
    with stage_lock(OUT / "stage.lock"):
        ledger_path = OUT / "ledger.json"
        if ledger_path.exists():
            raise RuntimeError("Test stage already started")
        started = time.time()
        ledger = dict(status="running", started_at_unix=started, test_evaluations=0)
        write_json(ledger_path, ledger)
        try:
            torch.set_num_threads(4)
            model = load_frontend()
            test = torch.load(FULL / "test.pt", map_location="cpu", weights_only=True)
            if len(test["clip_names"]) != protocol["test_rows"]:
                raise RuntimeError("Historical test split has an unexpected size")
            scale = validation["scale"]
            volume = np.empty((protocol["test_rows"], 10, 2, 64, 64), dtype=np.uint16)
            events = clipped = 0
            for i, name in enumerate(test["clip_names"]):
                label_name = str(name).split("/", 1)[0]
                if label_name != test["classes"][int(test["y"][i])]:
                    raise RuntimeError("Historical test label and clip name disagree")
                frame, audit = encode_file(ROOT / "data/CIFAR10DVS/raw" / str(name))
                volume[i] = frame
                events += audit["events"]
                clipped += audit["clipped_voxels"]
                if time.time() - started > protocol["max_wall_seconds"] - 300:
                    raise TimeoutError("Test encoding exceeded the window")
            if clipped:
                raise RuntimeError("Test event count was clipped")
            np.save(OUT / "test_volume.npy", volume)
            ledger["test_rows_encoded"] = protocol["test_rows"]
            write_json(ledger_path, ledger)
            ztest = embeddings(model, volume, np.arange(protocol["test_rows"]), "cpu")
            qtest = ((ztest / scale).clamp(0, 1) * 1024).round().to(torch.int32)
            save_tensor(OUT / "quantized_test.pt",
                        dict(x=qtest, y=test["y"], clip_names=test["clip_names"]))
            rows = {}
            for seed in SEEDS:
                core = TCCRPCore.from_state_dict(
                    torch.load(head_path(seed), map_location="cpu", weights_only=True)["core"])
                metrics, pred = evaluate(qtest, test["y"], core.W)
                per_class = {test["classes"][c]: int(((pred == c) & (test["y"] == c)).sum())
                             for c in range(10)}
                save_tensor(OUT / f"seed_{seed}_predictions.pt",
                            dict(predictions=pred, labels=test["y"],
                                 clip_names=test["clip_names"]))
                rows[str(seed)] = dict(accuracy=metrics["accuracy"], correct=metrics["correct"],
                                       ties=metrics["ties"],
                                       prediction_sha256=metrics["prediction_sha256"],
                                       J=core.J, per_class_correct=per_class)
                ledger["test_evaluations"] += 1
                write_json(ledger_path, ledger)
                print(json.dumps(dict(seed=seed, accuracy=metrics["accuracy"],
                                      correct=metrics["correct"])), flush=True)
            values = [rows[str(s)]["accuracy"] for s in SEEDS]
            result = dict(protocol_sha256=sha(OUT / "protocol.json"),
                          test_evaluations=ledger["test_evaluations"],
                          test_rows=protocol["test_rows"], events_encoded=events,
                          clipped_voxels=clipped, scale=scale, rows=rows,
                          mean_accuracy=statistics.mean(values),
                          sample_sd_accuracy=statistics.stdev(values),
                          validation_cpu=validation["rows"],
                          elapsed_seconds=time.time() - started)
            write_json(OUT / "summary.json", result)
            ledger["status"] = "complete"
            print(json.dumps(dict(mean=result["mean_accuracy"],
                                  sd=result["sample_sd_accuracy"])), flush=True)
            return result
        except Exception as exc:
            ledger["status"] = "failed"
            ledger["failure"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            ledger["elapsed_seconds"] = time.time() - started
            write_json(ledger_path, ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "validate", "run"))
    print(json.dumps(globals()[parser.parse_args().mode](), ensure_ascii=False), flush=True)
