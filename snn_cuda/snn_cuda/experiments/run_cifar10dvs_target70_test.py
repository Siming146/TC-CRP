"""One-time CPU test of the frozen full-event frontend and three A heads."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
import sys
import time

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
    evaluate, read_json, save_tensor, sha, stage_lock, write_json,
)
from snn_cuda.tc_crp_core import TCCRPCore

PILOT = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_target70_20260926"
CONFIRM = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_target70_cpu_confirm_20260926"
FULL = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_full_20260925"
PRIOR = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_count_probe_20260926"
OUT = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_target70_test_20260926"
DOC = ROOT / "docs/budget_tracking_v1/cifar10dvs_target70_test_protocol_20260926.md"
SEEDS = (101, 211, 307)
SOURCES = (
    "snn_cuda/snn_cuda/cifar10dvs_first_spike.py",
    "snn_cuda/snn_cuda/cifar10dvs_event_volume.py",
    "snn_cuda/snn_cuda/cifar10dvs_event_frontend.py",
    "snn_cuda/snn_cuda/experiments/run_cifar10dvs_target70.py",
    "snn_cuda/snn_cuda/experiments/run_cifar10dvs_target70_test.py",
    "snn_cuda/snn_cuda/tc_crp_core.py",
    "docs/budget_tracking_v1/cifar10dvs_target70_test_protocol_20260926.md",
)


def head_path(seed):
    return (PILOT / "epoch_40/A/seed_101/final.pt" if seed == 101 else
            CONFIRM / f"A/seed_{seed}/final.pt")


def prepare():
    if (OUT / "protocol.json").exists():
        raise RuntimeError("Test protocol already frozen")
    confirmation = read_json(CONFIRM / "summary.json")
    if (confirmation["test_evaluations"] != 0 or
            set(map(int, confirmation["rows"])) != set(SEEDS) or
            any(confirmation["rows"][str(seed)]["accuracy"] < 0.70 for seed in SEEDS)):
        raise RuntimeError("Predeclared validation gate did not pass")
    prior_manifest = read_json(FULL / "data_manifest.json")
    protocol = dict(schema="cifar10dvs-target70-single-test-v1",
                    model="epoch40 full-event frontend plus fixed-20-epoch A heads",
                    seeds=list(SEEDS), test_rows=1000, test_evaluations_max=3,
                    max_wall_seconds=600, gpu_seconds=0,
                    original_test_sha256=prior_manifest["splits"]["test"]["sha256"],
                    frozen_frontend_sha256=sha(PILOT / "epoch_40/frontend.pt"),
                    frozen_train_features_sha256=sha(PILOT / "epoch_40/features_train.pt"),
                    frozen_head_sha256={str(seed): sha(head_path(seed)) for seed in SEEDS},
                    confirmation_summary_sha256=sha(CONFIRM / "summary.json"),
                    train_volume_sha256=read_json(PILOT / "frames/manifest.json")["frame_sha256"],
                    train_split_sha256=sha(PRIOR / "indices.pt"),
                    source_sha256={path: sha(ROOT / path) for path in SOURCES},
                    note="Historical test split was used in earlier project stages; not project-level blind")
    write_json(OUT / "protocol.json", protocol)
    return dict(protocol_sha256=sha(OUT / "protocol.json"),
                test_rows=protocol["test_rows"], model_evaluations=3)


def run():
    protocol = read_json(OUT / "protocol.json")
    if any(sha(ROOT / path) != digest for path, digest in protocol["source_sha256"].items()):
        raise RuntimeError("Frozen source changed")
    if (sha(PILOT / "epoch_40/frontend.pt") != protocol["frozen_frontend_sha256"] or
            sha(PILOT / "epoch_40/features_train.pt") != protocol["frozen_train_features_sha256"] or
            sha(CONFIRM / "summary.json") != protocol["confirmation_summary_sha256"] or
            sha(PRIOR / "indices.pt") != protocol["train_split_sha256"] or
            any(sha(head_path(seed)) != protocol["frozen_head_sha256"][str(seed)] for seed in SEEDS)):
        raise RuntimeError("Frozen model or training split changed")
    with stage_lock(OUT / "stage.lock"):
        if (OUT / "ledger.json").exists():
            raise RuntimeError("Test stage already started")
        started = time.time()
        deadline = started + protocol["max_wall_seconds"]
        ledger = dict(status="running", started_at_unix=started, test_evaluations=0)
        write_json(OUT / "ledger.json", ledger)
        try:
            torch.set_num_threads(4)
            front = torch.load(PILOT / "epoch_40/frontend.pt", map_location="cpu", weights_only=True)
            model = EventResNetFrontend().eval()
            model.load_state_dict(front["state_dict"])
            train_volume = np.load(PILOT / "frames/train_volume.npy", mmap_mode="r")
            split = torch.load(PRIOR / "indices.pt", map_location="cpu", weights_only=True)
            train_rows = split["train"].numpy()
            ztrain = embeddings(model, train_volume, train_rows, "cpu")
            qtrain, _, scale = quantized_features(ztrain, ztrain[:1])
            saved_train = torch.load(PILOT / "epoch_40/features_train.pt",
                                     map_location="cpu", weights_only=False)
            if not torch.equal(qtrain, saved_train["x"]):
                raise RuntimeError("Train-only quantization scale does not reproduce frozen features")
            ledger["train_only_quantization_scale"] = scale
            ledger["train_quantization_exact"] = True
            write_json(OUT / "ledger.json", ledger)
            if time.time() >= deadline - 60:
                raise TimeoutError("No room to start test encoding")
            if sha(FULL / "test.pt") != protocol["original_test_sha256"]:
                raise RuntimeError("Historical test cache changed")
            test = torch.load(FULL / "test.pt", map_location="cpu", weights_only=True)
            if len(test["clip_names"]) != 1000 or len(test["y"]) != 1000:
                raise RuntimeError("Unexpected historical test split")
            volume = np.empty((1000, 10, 2, 64, 64), dtype=np.uint16)
            events = 0
            clipped = 0
            for i, name in enumerate(test["clip_names"]):
                if time.time() >= deadline - 30:
                    raise TimeoutError("Test encoding time cap reached")
                label_name = str(name).split("/", 1)[0]
                if label_name != test["classes"][int(test["y"][i])]:
                    raise RuntimeError("Historical test label and clip name disagree")
                frame, audit = encode_file(ROOT / "data/CIFAR10DVS/raw" / str(name))
                volume[i] = frame
                events += audit["events"]
                clipped += audit["clipped_voxels"]
            if clipped:
                raise RuntimeError("Test event count was clipped")
            np.save(OUT / "test_volume.npy", volume)
            ztest = embeddings(model, volume, np.arange(1000), "cpu")
            qtest = ((ztest / scale).clamp(0, 1) * 1024).round().to(torch.int32)
            save_tensor(OUT / "quantized_test.pt", dict(x=qtest, y=test["y"],
                                                         clip_names=test["clip_names"]))
            rows = {}
            for seed in SEEDS:
                core = TCCRPCore.from_state_dict(torch.load(head_path(seed), map_location="cpu",
                                                             weights_only=True)["core"])
                metrics, pred = evaluate(qtest, test["y"], core.W)
                per_class = {test["classes"][c]: int(((pred == c) & (test["y"] == c)).sum())
                             for c in range(10)}
                save_tensor(OUT / f"seed_{seed}_predictions.pt",
                            dict(predictions=pred, labels=test["y"],
                                 clip_names=test["clip_names"]))
                rows[str(seed)] = dict(accuracy=metrics["accuracy"],
                                      correct=metrics["correct"], ties=metrics["ties"],
                                      prediction_sha256=metrics["prediction_sha256"],
                                      J=core.J, per_class_correct=per_class)
                ledger["test_evaluations"] += 1
                write_json(OUT / "ledger.json", ledger)
            values = [rows[str(seed)]["accuracy"] for seed in SEEDS]
            result = dict(protocol_sha256=sha(OUT / "protocol.json"),
                          test_evaluations=ledger["test_evaluations"],
                          test_rows=1000, events_encoded=events,
                          clipped_voxels=clipped, quantization_scale=scale,
                          rows=rows, mean_accuracy=statistics.mean(values),
                          sample_sd_accuracy=statistics.stdev(values),
                          elapsed_seconds=time.time() - started)
            write_json(OUT / "summary.json", result)
            ledger["status"] = "complete"
            return result
        except Exception as exc:
            ledger["status"] = "failed"
            ledger["failure"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            ledger["elapsed_seconds"] = time.time() - started
            write_json(OUT / "ledger.json", ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    print(json.dumps(globals()[parser.parse_args().mode](), ensure_ascii=False), flush=True)
