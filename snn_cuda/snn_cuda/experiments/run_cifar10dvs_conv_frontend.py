"""CPU-only supervised local conv frontend followed by the frozen TC-CRP A head.

Development validation only. The historical CIFAR10-DVS test split is never read.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[3]
for candidate in (REPO, REPO / "snn_cuda"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from snn_cuda.experiments.run_cifar10dvs_full import fit_arm
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, save_tensor, sha, stage_lock, tensor_sha, write_json,
)
from snn_cuda.tc_crp_core import TCCRPCore

FULL = REPO / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_full_20260925"
PRIOR = REPO / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_count_probe_20260926"
OUT = REPO / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_conv_frontend_20260926"
SOURCE = "snn_cuda/snn_cuda/experiments/run_cifar10dvs_conv_frontend.py"
DOC = "docs/budget_tracking_v1/cifar10dvs_conv_frontend_protocol_20260926.md"
SEEDS = (101, 211, 307)
FRONT_SEED = 101
FRONT_EPOCHS = 40
FRONT_BATCH = 128
FRONT_LR = 0.001
FRONT_DECAY = 0.0001
QUANTILE = 0.999
POINTS = (491_520, 983_040, 1_966_080)
RUN_LIMIT = 600


class LocalConv(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.front = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
            nn.AvgPool2d(2),
        )
        self.temporary_head = nn.Linear(2048, 10)

    def embedding(self, image: torch.Tensor) -> torch.Tensor:
        return self.front(image).flatten(1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.temporary_head(self.embedding(image))


def image_of(latency: torch.Tensor) -> torch.Tensor:
    if latency.dtype != torch.int32 or latency.ndim != 2 or latency.shape[1] != 2048:
        raise ValueError("Expected 2048-dimensional int32 first-event latency")
    return (1024.0 - latency.to(torch.float32)).reshape(-1, 2, 32, 32) / 1024.0


def quantize(embedding: torch.Tensor, scale: float) -> torch.Tensor:
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("Quantization scale must be positive and finite")
    if not bool(torch.isfinite(embedding).all()) or bool((embedding < -1e-6).any()):
        raise ValueError("Invalid nonnegative frozen conv embedding")
    return ((embedding / scale).clamp(0, 1) * 1024).round().to(torch.int32)


def self_check() -> dict:
    torch.manual_seed(7)
    model = LocalConv().eval()
    z = model.embedding(torch.rand(2, 2, 32, 32))
    if z.shape != (2, 2048) or bool((z < 0).any()):
        raise AssertionError("Frontend did not expose 2048 nonnegative local features")
    q = quantize(torch.tensor([[0.0, 0.5, 2.0]]), 1.0)
    if q.tolist() != [[0, 512, 1024]]:
        raise AssertionError("Quantizer clipping or rounding failed")
    return dict(front_shape=list(z.shape), quantized_example=q.tolist())


def frozen_data():
    pack = load_tensor(FULL / "train.pt")
    ids = load_tensor(PRIOR / "indices.pt")
    tr, val = ids["train"], ids["validation"]
    if (tuple(pack["x"].shape) != (9000, 2048) or len(tr) != 8100 or
            len(val) != 900 or not torch.equal(torch.bincount(pack["y"][val], minlength=10),
                                                 torch.full((10,), 90))):
        raise RuntimeError("Historical feature cache or internal split changed")
    return pack, tr, val


def freeze() -> dict:
    if (OUT / "protocol.json").exists():
        raise RuntimeError("Conv protocol already frozen")
    frozen_data()
    prior_refs = {}
    for seed in SEEDS:
        dest = PRIOR / "first" / f"seed_{seed}"
        prior_refs[str(seed)] = dict(
            checkpoint_sha256=sha(dest / f"budget_{POINTS[-1]}.pt"),
            validation_sha256=sha(dest / f"validation_{POINTS[-1]}.json"),
            predictions_sha256=sha(dest / f"validation_{POINTS[-1]}_predictions.pt"),
        )
    protocol = dict(
        schema="cifar10dvs-conv-front-a-v1", authorization="User: 解决无隐藏层线性分类器的局部形状学习问题; clarified: conventionally trained conv plus constrained A head",
        input="frozen original CIFAR10-DVS first-event train cache; activity=(1024-latency)/1024",
        train_rows=8100, validation_rows=900, test_rows_loaded=0,
        front_seed=FRONT_SEED, front_epochs=FRONT_EPOCHS, front_batch=FRONT_BATCH,
        front_optimizer="AdamW", front_lr=FRONT_LR, front_weight_decay=FRONT_DECAY,
        front_architecture="Conv2d 2-32 3x3 BN ReLU; Conv2d 32-8 3x3 BN ReLU; AvgPool2d 2; flatten 2048; temporary Linear 2048-10",
        front_training="cross entropy on fit rows only, fixed epochs, no validation selection",
        quantization="train-embedding 99.9 percentile scale; clamp/round to int32 [0,1024]",
        head_method="frozen A", head_seeds=list(SEEDS), head_k=128, head_batch=128,
        head_bound=10**9, head_margin=1, head_epochs_max=20, head_points=list(POINTS),
        primary="conv-embedded A minus raw-first A validation accuracy at largest fixed J, paired by head seed",
        validation_rule="front float head once after fixed training; constrained head only after all 3 fits",
        execution="CPU only", max_wall_seconds=RUN_LIMIT,
        source_train_sha256=sha(FULL / "train.pt"),
        split_sha256=sha(PRIOR / "indices.pt"), prior_protocol_sha256=sha(PRIOR / "protocol.json"),
        prior_refs=prior_refs,
        source_sha256={SOURCE: sha(REPO / SOURCE), DOC: sha(REPO / DOC),
                       "snn_cuda/snn_cuda/tc_crp_core.py": sha(REPO / "snn_cuda/snn_cuda/tc_crp_core.py"),
                       "snn_cuda/snn_cuda/pairing.py": sha(REPO / "snn_cuda/snn_cuda/pairing.py"),
                       "snn_cuda/snn_cuda/experiments/run_publication_v22.py": sha(REPO / "snn_cuda/snn_cuda/experiments/run_publication_v22.py"),
                       "snn_cuda/snn_cuda/experiments/run_cifar10dvs_full.py": sha(REPO / "snn_cuda/snn_cuda/experiments/run_cifar10dvs_full.py")},
        claim_boundary="only A head satisfies paired integer unit action; trainable conv does not",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protocol.json", protocol)
    return protocol


@torch.no_grad()
def frontend_predictions(model: LocalConv, image: torch.Tensor) -> torch.Tensor:
    logits = []
    for start in range(0, len(image), 256):
        logits.append(model(image[start:start + 256]))
    score = torch.cat(logits)
    maximum, pred = score.max(1)
    pred[(score == maximum[:, None]).sum(1) != 1] = -1
    return pred


@torch.no_grad()
def embed_all(model: LocalConv, image: torch.Tensor) -> torch.Tensor:
    return torch.cat([model.embedding(image[start:start + 256])
                      for start in range(0, len(image), 256)])


def run() -> dict:
    protocol = read_json(OUT / "protocol.json")
    if any(sha(REPO / path) != digest for path, digest in protocol["source_sha256"].items()):
        raise RuntimeError("Frozen source or protocol prose changed")
    if (sha(FULL / "train.pt") != protocol["source_train_sha256"] or
            sha(PRIOR / "indices.pt") != protocol["split_sha256"]):
        raise RuntimeError("Frozen input/split changed")
    for seed in SEEDS:
        dest = PRIOR / "first" / f"seed_{seed}"
        expected = protocol["prior_refs"][str(seed)]
        for name, key in ((f"budget_{POINTS[-1]}.pt", "checkpoint_sha256"),
                          (f"validation_{POINTS[-1]}.json", "validation_sha256"),
                          (f"validation_{POINTS[-1]}_predictions.pt", "predictions_sha256")):
            if sha(dest / name) != expected[key]:
                raise RuntimeError("Frozen comparison record changed")
    with stage_lock(OUT / "stage.lock"):
        ledger_path = OUT / "ledger.json"
        if ledger_path.exists():
            raise RuntimeError("Conv stage has already started")
        started = time.time()
        deadline = started + RUN_LIMIT
        ledger = dict(status="running", started_at_unix=started, front_epochs=[], head_cells={},
                      head_validation={})
        write_json(ledger_path, ledger)
        try:
            torch.set_num_threads(4)
            ledger["self_check"] = self_check()
            # The check uses a separate RNG seed; reset before actual model init.
            torch.manual_seed(FRONT_SEED)
            pack, tr, val = frozen_data()
            xtr, xv = image_of(pack["x"][tr]), image_of(pack["x"][val])
            ytr, yv = pack["y"][tr], pack["y"][val]
            model = LocalConv()
            optimizer = torch.optim.AdamW(model.parameters(), lr=FRONT_LR,
                                           weight_decay=FRONT_DECAY)
            order_rng = torch.Generator().manual_seed(FRONT_SEED)
            for epoch in range(1, FRONT_EPOCHS + 1):
                if time.time() >= deadline:
                    raise TimeoutError("Frontend training window expired")
                model.train()
                perm = torch.randperm(len(ytr), generator=order_rng)
                loss_sum = 0.0
                for start in range(0, len(ytr), FRONT_BATCH):
                    ids = perm[start:start + FRONT_BATCH]
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(xtr[ids]), ytr[ids])
                    loss.backward()
                    optimizer.step()
                    loss_sum += float(loss.detach()) * len(ids)
                ledger["front_epochs"].append(dict(epoch=epoch, train_cross_entropy=loss_sum / len(ytr)))
                write_json(ledger_path, ledger)
                if epoch == 1 or epoch % 10 == 0:
                    print(json.dumps(dict(front_epoch=epoch, train_loss=loss_sum / len(ytr))), flush=True)
            model.eval()
            save_tensor(OUT / "frontend.pt", dict(state_dict=model.state_dict(),
                                                   architecture=protocol["front_architecture"],
                                                   seed=FRONT_SEED, epochs=FRONT_EPOCHS))
            front_train = embed_all(model, xtr)
            front_val = embed_all(model, xv)
            if tuple(front_train.shape) != (8100, 2048) or tuple(front_val.shape) != (900, 2048):
                raise ArithmeticError("Frozen frontend feature shape changed")
            flat = front_train.flatten()
            rank = math.ceil(QUANTILE * flat.numel())
            scale = float(torch.kthvalue(flat, rank).values)
            if scale <= 0 or not math.isfinite(scale):
                raise ArithmeticError("Frontend collapsed before train-only scaling")
            qtr, qv = quantize(front_train, scale), quantize(front_val, scale)
            save_tensor(OUT / "quantized_train.pt", dict(x=qtr, y=ytr, row_ids=tr))
            save_tensor(OUT / "quantized_validation.pt", dict(x=qv, y=yv, row_ids=val))
            ledger["quantization"] = dict(scale=scale,
                                           clipped_train_fraction=float((front_train > scale).float().mean()),
                                           zero_train_fraction=float((qtr == 0).float().mean()),
                                           zero_validation_fraction=float((qv == 0).float().mean()),
                                           train_sha256=sha(OUT / "quantized_train.pt"),
                                           validation_sha256=sha(OUT / "quantized_validation.pt"))
            write_json(ledger_path, ledger)
            pred_front = frontend_predictions(model, xv)
            front_metrics = dict(accuracy=float((pred_front == yv).double().mean()),
                                 n=len(yv), correct=int((pred_front == yv).sum()),
                                 ties=int((pred_front == -1).sum()),
                                 prediction_sha256=tensor_sha(pred_front))
            save_tensor(OUT / "frontend_validation_predictions.pt",
                        dict(predictions=pred_front, labels=yv, row_ids=val))
            write_json(OUT / "frontend_validation.json",
                       dict(metrics=front_metrics, frontend_sha256=sha(OUT / "frontend.pt"),
                            protocol_sha256=sha(OUT / "protocol.json")))
            ledger["frontend_validation"] = front_metrics
            write_json(ledger_path, ledger)
            print(json.dumps(dict(frontend_validation=front_metrics["accuracy"],
                                  quantization_scale=scale)), flush=True)
            torch.set_num_threads(1)
            config = dict(classes=10, dim=2048, k=128, bound=10**9, batch=128,
                          epochs_max=20, points=list(POINTS))
            protocol_hash = sha(OUT / "protocol.json")
            for seed in SEEDS:
                key = f"A/seed_{seed}"
                state = fit_arm("A", seed, qtr, ytr, config, OUT / key, protocol_hash, deadline)
                cell = dict(status=state["status"], J=state["core"]["J"],
                            epochs=state["epochs"], samples_seen=state["samples_seen"],
                            vote_calls=state["vote_calls"],
                            elapsed_seconds=state["elapsed_seconds"],
                            order_hashes=state["order_hashes"])
                if cell["status"] != "complete" or cell["J"] != POINTS[-1]:
                    raise RuntimeError("Constrained head did not reach its frozen endpoint")
                write_json(OUT / key / "result.json", cell)
                ledger["head_cells"][key] = cell
                write_json(ledger_path, ledger)
                print(json.dumps(dict(head=key, J=cell["J"], epochs=cell["epochs"])), flush=True)
            ledger["all_head_fitting_finished_at_unix"] = time.time()
            write_json(ledger_path, ledger)
            for seed in SEEDS:
                key = f"A/seed_{seed}"
                for point in POINTS:
                    if time.time() >= deadline:
                        raise TimeoutError("Head validation deadline expired")
                    path = OUT / key / f"budget_{point}.pt"
                    state = load_tensor(path)
                    core = TCCRPCore.from_state_dict(state["core"])
                    if core.J != point:
                        raise ArithmeticError("Constrained head checkpoint J mismatch")
                    metrics, pred = evaluate(qv, yv, core.W)
                    save_tensor(OUT / key / f"validation_{point}_predictions.pt",
                                dict(predictions=pred, labels=yv, row_ids=val))
                    write_json(OUT / key / f"validation_{point}.json",
                               dict(metrics=metrics, checkpoint_sha256=sha(path),
                                    protocol_sha256=protocol_hash, point=point))
                    ledger["head_validation"][f"{key}/J_{point}"] = metrics["accuracy"]
                    write_json(ledger_path, ledger)
                    print(json.dumps(dict(head_validation=key, J=point,
                                          accuracy=metrics["accuracy"])), flush=True)
            result = summarize()
            ledger["status"] = "complete"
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
    front = read_json(OUT / "frontend_validation.json")
    front_saved = load_tensor(OUT / "frontend_validation_predictions.pt")
    if (front["protocol_sha256"] != protocol_hash or
            front["frontend_sha256"] != sha(OUT / "frontend.pt") or
            front["metrics"]["prediction_sha256"] != tensor_sha(front_saved["predictions"])):
        raise ArithmeticError("Frontend saved prediction audit failed")
    rows = {}
    for seed in SEEDS:
        cell = {}
        key = f"A/seed_{seed}"
        for point in POINTS:
            root = OUT / key
            receipt = read_json(root / f"validation_{point}.json")
            saved = load_tensor(root / f"validation_{point}_predictions.pt")
            if (receipt["protocol_sha256"] != protocol_hash or
                    receipt["checkpoint_sha256"] != sha(root / f"budget_{point}.pt") or
                    receipt["metrics"]["prediction_sha256"] != tensor_sha(saved["predictions"]) or
                    receipt["metrics"]["correct"] != int((saved["predictions"] == saved["labels"]).sum()) or
                    len(saved["labels"]) != 900):
                raise ArithmeticError("Constrained head saved prediction audit failed")
            cell[str(point)] = receipt["metrics"]["accuracy"]
        baseline = read_json(PRIOR / "first" / f"seed_{seed}" / f"validation_{POINTS[-1]}.json")
        cell["baseline_final_accuracy"] = baseline["metrics"]["accuracy"]
        cell["conv_minus_baseline_final"] = cell[str(POINTS[-1])] - cell["baseline_final_accuracy"]
        rows[str(seed)] = cell
    result = dict(schema=protocol["schema"], complete=True, validation_only=True,
                  protocol_sha256=protocol_hash, frontend_accuracy=front["metrics"]["accuracy"],
                  rows=rows, mean_conv_head=sum(rows[str(s)][str(POINTS[-1])] for s in SEEDS) / len(SEEDS),
                  mean_baseline=sum(rows[str(s)]["baseline_final_accuracy"] for s in SEEDS) / len(SEEDS),
                  note="Only the A head has integer zero-sum unit modifications; conv weights use AdamW")
    write_json(OUT / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "summarize"))
    print(json.dumps(globals()[parser.parse_args().mode](), ensure_ascii=False), flush=True)
