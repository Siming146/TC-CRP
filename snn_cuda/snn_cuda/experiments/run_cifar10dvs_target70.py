"""Pilot: full-event supervised frontend followed by the frozen A head.

The run uses only the historical 9000-record training pool and its existing
8100/900 internal split. It requires a matching, separate approval.json before
any GPU training. The historical test split is never loaded here.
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
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
for candidate in (ROOT, ROOT / "snn_cuda"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from snn_cuda.cifar10dvs_event_frontend import EventResNetFrontend, normalize_volume
from snn_cuda.experiments.run_cifar10dvs_full import fit_arm, gpu_gate
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, save_tensor, sha, stage_lock, write_json,
)
from snn_cuda.tc_crp_core import TCCRPCore

FULL = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_full_20260925"
PRIOR = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_count_probe_20260926"
OUT = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_target70_20260926"
FRAMES = OUT / "frames"
EPOCHS = 120
CHECKPOINTS = (40, 80, 120)
HEAD_SEEDS = (101, 211, 307)
POINTS = (491_520, 983_040, 1_966_080)
BATCH = 32
MAX_WALL_SECONDS = 7200
SOURCES = (
    "snn_cuda/snn_cuda/cifar10dvs_event_volume.py",
    "snn_cuda/snn_cuda/cifar10dvs_event_frontend.py",
    "snn_cuda/snn_cuda/experiments/run_cifar10dvs_target70.py",
    "snn_cuda/snn_cuda/tc_crp_core.py",
    "snn_cuda/snn_cuda/pairing.py",
    "snn_cuda/snn_cuda/experiments/run_cifar10dvs_full.py",
    "docs/budget_tracking_v1/cifar10dvs_target70_protocol_20260926.md",
)


def self_check():
    torch.set_num_threads(4)
    x = normalize_volume(torch.randint(0, 40, (2, 10, 2, 64, 64), dtype=torch.int32))
    model = EventResNetFrontend()
    z = model.embedding(x)
    score = model(x)
    if z.shape != (2, 2048) or score.shape != (2, 10) or bool((z < 0).any()):
        raise AssertionError("Event frontend shape or nonnegative output failed")
    score.sum().backward()
    if model.stem[0].weight.grad is None:
        raise AssertionError("Supervised frontend has no gradient")
    return dict(input_shape=list(x.shape), embedding_shape=list(z.shape),
                parameter_count=sum(p.numel() for p in model.parameters()))


def prepare():
    if (OUT / "protocol.json").exists():
        raise RuntimeError("Protocol already frozen")
    manifest = read_json(FRAMES / "manifest.json")
    if manifest["rows"] != 9000 or manifest["clipped_voxels"] != 0:
        raise RuntimeError("Event-volume identity or exact count audit failed")
    if sha(FRAMES / "train_volume.npy") != manifest["frame_sha256"]:
        raise RuntimeError("Prepared event volumes changed")
    check = self_check()
    protocol = dict(
        schema="cifar10dvs-target70-pilot-v1", approval_required=True,
        input="10 equal-event slices, 2 polarities, 64x64, full clip; log1p(count)/log1p(255)",
        train_rows=8100, validation_rows=900, test_rows_loaded=0,
        split_sha256=sha(PRIOR / "indices.pt"),
        train_pool_sha256=sha(FULL / "train.pt"),
        frame_manifest_sha256=sha(FRAMES / "manifest.json"),
        frame_sha256=manifest["frame_sha256"],
        frontend="EventResNetFrontend; 20-channel time-as-channels residual CNN; 2048 nonnegative features",
        frontend_seed=101, epochs=EPOCHS, batch=BATCH,
        optimizer="AdamW", lr=0.0005, weight_decay=0.0001,
        scheduler="cosine to zero", label_smoothing=0.05,
        augmentation="random horizontal flip, shared-batch random translation <= 4 pixels",
        checkpoints=list(CHECKPOINTS),
        quantization="each checkpoint: train-only 99.9 percentile; nonnegative int32 [0,1024]",
        head="unchanged TCCRPCore A", head_seeds=list(HEAD_SEEDS),
        head_k=128, head_batch=128, head_bound=10**9,
        head_points=list(POINTS), head_max_epochs=20,
        endpoint="all float and A validation results at fixed 40/80/120 epochs; no test",
        hardware="single RTX 4050 6GB GPU; A head CPU", max_wall_seconds=MAX_WALL_SECONDS,
        source_sha256={path: sha(ROOT / path) for path in SOURCES},
        self_check=check,
        claim_boundary="Only the A head follows zero-sum integer +/-1 updates; frontend uses AdamW",
    )
    write_json(OUT / "protocol.json", protocol)
    return dict(protocol_sha256=sha(OUT / "protocol.json"), self_check=check)


def check_approval(protocol):
    path = OUT / "approval.json"
    if not path.exists():
        raise RuntimeError("GPU pilot requires a separate user approval.json")
    approval = read_json(path)
    if (approval.get("protocol_sha256") != sha(OUT / "protocol.json") or
            approval.get("max_wall_seconds") != protocol["max_wall_seconds"] or
            approval.get("status") != "approved" or
            not approval.get("user_message")):
        raise RuntimeError("Approval does not match frozen protocol and GPU limit")


def batches(volume, indices, batch_size, *, shuffle=False, generator=None):
    order = torch.randperm(len(indices), generator=generator).numpy() if shuffle else np.arange(len(indices))
    for start in range(0, len(indices), batch_size):
        rows = indices[order[start:start + batch_size]]
        raw = torch.from_numpy(np.asarray(volume[rows], dtype=np.int32))
        yield normalize_volume(raw)


def augment(x):
    flips = torch.rand(len(x), device=x.device) < 0.5
    x[flips] = x[flips].flip(-1)
    if torch.rand(()) < 0.5:
        dx = int(torch.randint(-4, 5, ()).item())
        dy = int(torch.randint(-4, 5, ()).item())
        padded = F.pad(x, (4, 4, 4, 4))
        x = padded[:, :, 4 + dy:4 + dy + 64, 4 + dx:4 + dx + 64]
    return x


@torch.no_grad()
def embeddings(model, volume, indices, device):
    model.eval()
    parts = []
    for x in batches(volume, indices, 64):
        parts.append(model.embedding(x.to(device)).float().cpu())
    return torch.cat(parts)


@torch.no_grad()
def float_validation(model, volume, indices, labels, device):
    model.eval()
    correct = 0
    for start, x in enumerate(batches(volume, indices, 64)):
        rows = indices[start * 64:start * 64 + len(x)]
        scores = model(x.to(device)).float().cpu()
        correct += int((scores.argmax(1) == labels[rows]).sum())
    return correct / len(indices)


def quantized_features(train, validation):
    flat = train.flatten()
    rank = math.ceil(0.999 * flat.numel())
    scale = float(torch.kthvalue(flat, rank).values)
    if not math.isfinite(scale) or scale <= 0:
        raise RuntimeError("Frontend embedding collapsed")
    def quantize(x):
        return ((x / scale).clamp(0, 1) * 1024).round().to(torch.int32)
    return quantize(train), quantize(validation), scale


def run():
    protocol = read_json(OUT / "protocol.json")
    check_approval(protocol)
    if not torch.cuda.is_available():
        raise RuntimeError("Frozen GPU pilot requires CUDA")
    gpu_gate()
    if any(sha(ROOT / path) != digest for path, digest in protocol["source_sha256"].items()):
        raise RuntimeError("Frozen source changed")
    if (sha(FRAMES / "manifest.json") != protocol["frame_manifest_sha256"] or
            sha(FRAMES / "train_volume.npy") != protocol["frame_sha256"] or
            sha(PRIOR / "indices.pt") != protocol["split_sha256"] or
            sha(FULL / "train.pt") != protocol["train_pool_sha256"]):
        raise RuntimeError("Frozen data or split changed")
    with stage_lock(OUT / "stage.lock"):
        if (OUT / "ledger.json").exists():
            raise RuntimeError("Pilot already started")
        started = time.time()
        deadline = started + MAX_WALL_SECONDS
        ledger = dict(status="running", started_at_unix=started, checkpoints=[])
        write_json(OUT / "ledger.json", ledger)
        try:
            torch.set_num_threads(4)
            pack = load_tensor(FULL / "train.pt")
            split = load_tensor(PRIOR / "indices.pt")
            tr = split["train"].numpy()
            va = split["validation"].numpy()
            labels = pack["y"]
            volume = np.load(FRAMES / "train_volume.npy", mmap_mode="r")
            if volume.shape != (9000, 10, 2, 64, 64):
                raise RuntimeError("Event-volume shape changed")
            torch.manual_seed(101)
            torch.cuda.manual_seed_all(101)
            model = EventResNetFrontend().cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.0001)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
            scaler = torch.amp.GradScaler("cuda")
            order_rng = torch.Generator().manual_seed(101)
            for epoch in range(1, EPOCHS + 1):
                if time.time() >= deadline - 60:
                    raise TimeoutError("Pilot stopped before next epoch")
                model.train()
                total_loss = 0.0
                order = torch.randperm(len(tr), generator=order_rng).numpy()
                for start in range(0, len(tr), BATCH):
                    rows = tr[order[start:start + BATCH]]
                    raw = torch.from_numpy(np.asarray(volume[rows], dtype=np.int32))
                    x = augment(normalize_volume(raw).cuda(non_blocking=True))
                    y = labels[rows].cuda(non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.float16):
                        score = model(x)
                        loss = F.cross_entropy(score, y, label_smoothing=0.05)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    total_loss += float(loss.detach()) * len(rows)
                scheduler.step()
                ledger.setdefault("epochs", []).append(dict(epoch=epoch, loss=total_loss / len(tr)))
                write_json(OUT / "ledger.json", ledger)
                if epoch not in CHECKPOINTS:
                    continue
                if time.time() >= deadline - 60:
                    raise TimeoutError("Pilot stopped before checkpoint evaluation")
                root = OUT / f"epoch_{epoch}"
                save_tensor(root / "frontend.pt", dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                                                        epoch=epoch))
                front_val_acc = float_validation(model, volume, va, labels, "cuda")
                ztr = embeddings(model, volume, tr, "cuda")
                zva = embeddings(model, volume, va, "cuda")
                qtr, qva, scale = quantized_features(ztr, zva)
                save_tensor(root / "features_train.pt", dict(x=qtr, y=labels[tr], rows=tr))
                save_tensor(root / "features_validation.pt", dict(x=qva, y=labels[va], rows=va))
                config = dict(classes=10, dim=2048, k=128, bound=10**9,
                              batch=128, epochs_max=20, points=list(POINTS))
                head_rows = {}
                for seed in HEAD_SEEDS:
                    state = fit_arm("A", seed, qtr, labels[tr], config,
                                    root / f"A/seed_{seed}", sha(OUT / "protocol.json"), deadline)
                    if state["status"] != "complete" or state["core"]["J"] != POINTS[-1]:
                        raise RuntimeError(f"A head seed {seed} did not reach fixed J")
                    core = TCCRPCore.from_state_dict(state["core"])
                    metrics, pred = evaluate(qva, labels[va], core.W)
                    save_tensor(root / f"A/seed_{seed}/validation_predictions.pt",
                                dict(predictions=pred, labels=labels[va], rows=va))
                    head_rows[str(seed)] = dict(accuracy=metrics["accuracy"],
                                                correct=metrics["correct"], J=core.J,
                                                samples_seen=state["samples_seen"])
                report = dict(epoch=epoch, frontend_validation_accuracy=front_val_acc,
                              quantization_scale=scale, A=head_rows,
                              A_mean_accuracy=sum(row["accuracy"] for row in head_rows.values()) / len(head_rows),
                              elapsed_seconds=time.time() - started)
                write_json(root / "validation.json", report)
                ledger["checkpoints"].append(report)
                write_json(OUT / "ledger.json", ledger)
                print(json.dumps(report), flush=True)
            ledger["status"] = "complete"
            summary = dict(protocol_sha256=sha(OUT / "protocol.json"),
                           checkpoints=ledger["checkpoints"],
                           best_validation_epoch=max(ledger["checkpoints"],
                                                     key=lambda row: row["A_mean_accuracy"])["epoch"],
                           test_evaluations=0)
            write_json(OUT / "summary.json", summary)
            return summary
        except Exception as exc:
            ledger["status"] = "failed"
            ledger["failure"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            ledger["elapsed_seconds"] = time.time() - started
            write_json(OUT / "ledger.json", ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("self_check", "prepare", "run"))
    print(json.dumps(globals()[parser.parse_args().mode](), ensure_ascii=False), flush=True)
