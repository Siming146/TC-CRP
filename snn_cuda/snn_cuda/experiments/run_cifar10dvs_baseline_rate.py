"""CPU training-rate baselines on the exact CIFAR10-DVS 8100-row fit split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[3]
for candidate in (REPO, REPO / "snn_cuda"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from snn_cuda.experiments.run_cifar10dvs_conv_frontend import (
    FULL, LocalConv, POINTS, PRIOR, frozen_data, image_of,
)
from snn_cuda.experiments.run_cifar10dvs_full import fit_arm
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, save_tensor, sha, stage_lock, write_json,
)
from snn_cuda.tc_crp_core import TCCRPCore

OUT = REPO / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_baseline_rate_20260926"
SOURCE = "snn_cuda/snn_cuda/experiments/run_cifar10dvs_baseline_rate.py"
DOC = "docs/budget_tracking_v1/cifar10dvs_baseline_rate_protocol_20260926.md"
BATCH = 128
THREADS = 4
SEED = 101
LIMIT = 600


def make_model(name: str) -> nn.Module:
    if name == "float_linear":
        return nn.Linear(2048, 10)
    if name == "mlp":
        return nn.Sequential(nn.Linear(2048, 256), nn.ReLU(), nn.Linear(256, 10))
    if name == "cnn":
        return LocalConv()
    raise ValueError(name)


def freeze() -> dict:
    if (OUT / "protocol.json").exists():
        raise RuntimeError("Baseline-rate protocol already frozen")
    frozen_data()
    protocol = dict(schema="cifar10dvs-baseline-rate-v1", train_rows=8100,
                    validation_rows=900, original_test_rows_loaded=0,
                    device="CPU", threads=THREADS, batch=BATCH, seed=SEED,
                    methods=["A", "float_linear", "mlp", "cnn"],
                    A_points=list(POINTS), A_k=128, A_epochs_max=20,
                    float_epochs=100, mlp_epochs=100, cnn_epochs=40,
                    optimizer="AdamW", lr=0.001, weight_decay=0.0001,
                    timing="training loops only; A fit_arm includes frozen core checkpoint/invariant cost",
                    max_wall_seconds=LIMIT,
                    train_sha256=sha(FULL / "train.pt"),
                    split_sha256=sha(PRIOR / "indices.pt"),
                    source_sha256={SOURCE: sha(REPO / SOURCE), DOC: sha(REPO / DOC),
                                   "snn_cuda/snn_cuda/tc_crp_core.py": sha(REPO / "snn_cuda/snn_cuda/tc_crp_core.py"),
                                   "snn_cuda/snn_cuda/experiments/run_cifar10dvs_full.py": sha(REPO / "snn_cuda/snn_cuda/experiments/run_cifar10dvs_full.py")})
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protocol.json", protocol)
    return protocol


@torch.no_grad()
def evaluate_nn(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict:
    model.eval()
    score = torch.cat([model(x[i:i + 256]) for i in range(0, len(y), 256)])
    maximum, pred = score.max(1)
    pred[(score == maximum[:, None]).sum(1) != 1] = -1
    return dict(accuracy=float((pred == y).double().mean()), correct=int((pred == y).sum()),
                rows=len(y), ties=int((pred == -1).sum()))


def train_nn(name: str, model: nn.Module, x: torch.Tensor, y: torch.Tensor,
             epochs: int, deadline: float) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    rng = torch.Generator().manual_seed(SEED)
    epoch_seconds = []
    losses = []
    for epoch in range(1, epochs + 1):
        if time.time() >= deadline:
            raise TimeoutError("Baseline-rate CPU window expired")
        model.train()
        tic = time.perf_counter()
        order = torch.randperm(len(y), generator=rng)
        loss_sum = 0.0
        for lo in range(0, len(y), BATCH):
            rows = order[lo:lo + BATCH]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[rows]), y[rows])
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(rows)
        elapsed = time.perf_counter() - tic
        epoch_seconds.append(elapsed)
        losses.append(loss_sum / len(y))
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(json.dumps(dict(method=name, epoch=epoch,
                                  epoch_seconds=elapsed, train_loss=losses[-1])), flush=True)
    path = OUT / name / "model.pt"
    save_tensor(path, dict(state_dict=model.state_dict(), epochs=epochs,
                           seed=SEED, method=name))
    seconds = sum(epoch_seconds)
    return dict(method=name, epochs=epochs, samples_seen=len(y) * epochs,
                train_seconds=seconds, samples_per_second=len(y) * epochs / seconds,
                epoch_seconds=epoch_seconds, first_train_loss=losses[0],
                final_train_loss=losses[-1], parameter_count=sum(p.numel() for p in model.parameters()),
                checkpoint_sha256=sha(path))


def run() -> dict:
    protocol = read_json(OUT / "protocol.json")
    if (sha(FULL / "train.pt") != protocol["train_sha256"] or
            sha(PRIOR / "indices.pt") != protocol["split_sha256"] or
            any(sha(REPO / path) != digest for path, digest in protocol["source_sha256"].items())):
        raise RuntimeError("Frozen inputs, code or protocol changed")
    with stage_lock(OUT / "stage.lock"):
        if (OUT / "ledger.json").exists():
            raise RuntimeError("Baseline-rate run already started")
        started = time.time()
        deadline = started + LIMIT
        ledger = dict(status="running", started_at_unix=started,
                      methods={}, validation={}, python=platform.python_version(),
                      torch=torch.__version__)
        write_json(OUT / "ledger.json", ledger)
        try:
            torch.set_num_threads(THREADS)
            pack, tr, val = frozen_data()
            xtr, ytr = pack["x"][tr], pack["y"][tr]
            xv, yv = pack["x"][val], pack["y"][val]
            protocol_hash = sha(OUT / "protocol.json")
            config = dict(classes=10, dim=2048, k=128, bound=10**9,
                          batch=BATCH, epochs_max=20, points=list(POINTS))
            a_state = fit_arm("A", SEED, xtr, ytr, config, OUT / "A",
                              protocol_hash, deadline)
            if a_state["status"] != "complete" or a_state["core"]["J"] != POINTS[-1]:
                raise RuntimeError("A did not reach fixed budget")
            a_seconds = a_state["elapsed_seconds"]
            ledger["methods"]["A"] = dict(method="A", epochs=a_state["epochs"],
                 samples_seen=a_state["samples_seen"], vote_calls=a_state["vote_calls"],
                 train_seconds=a_seconds,
                 samples_per_second=a_state["samples_seen"] / a_seconds,
                 J=a_state["core"]["J"], checkpoint_sha256=sha(OUT / "A" / "final.pt"),
                 parameter_count=10 * 2048)
            write_json(OUT / "ledger.json", ledger)
            print(json.dumps(ledger["methods"]["A"]), flush=True)

            image_train, image_val = image_of(xtr), image_of(xv)
            flat_train, flat_val = image_train.flatten(1), image_val.flatten(1)
            inputs = {"float_linear": (flat_train, flat_val),
                      "mlp": (flat_train, flat_val),
                      "cnn": (image_train, image_val)}
            for name, epochs in (("float_linear", 100), ("mlp", 100), ("cnn", 40)):
                torch.manual_seed(SEED)
                model = make_model(name)
                fit, _ = inputs[name]
                ledger["methods"][name] = train_nn(name, model, fit, ytr, epochs, deadline)
                write_json(OUT / "ledger.json", ledger)
            ledger["all_training_finished_at_unix"] = time.time()
            write_json(OUT / "ledger.json", ledger)

            core = TCCRPCore.from_state_dict(load_tensor(OUT / "A" / "final.pt")["core"])
            core.check_invariants()
            ledger["validation"]["A"] = evaluate(xv, yv, core.W)[0]
            for name in ("float_linear", "mlp", "cnn"):
                torch.manual_seed(SEED)
                model = make_model(name)
                model.load_state_dict(load_tensor(OUT / name / "model.pt")["state_dict"])
                ledger["validation"][name] = evaluate_nn(model, inputs[name][1], yv)
            ledger["status"] = "complete"
            ledger["elapsed_window_seconds"] = time.time() - started
            write_json(OUT / "ledger.json", ledger)
            return summarize(ledger)
        except Exception as exc:
            ledger["status"] = "failed"
            ledger["failure"] = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            ledger["elapsed_window_seconds"] = time.time() - started
            write_json(OUT / "ledger.json", ledger)


def summarize(ledger: dict | None = None) -> dict:
    ledger = ledger or read_json(OUT / "ledger.json")
    if ledger["status"] != "complete":
        raise RuntimeError("Baseline-rate run incomplete")
    rows = {name: dict(ledger["methods"][name],
                       validation_accuracy=ledger["validation"][name]["accuracy"])
            for name in ("A", "float_linear", "mlp", "cnn")}
    result = dict(schema="cifar10dvs-baseline-rate-results-v1", rows=rows,
                  train_rows=8100, validation_rows=900, original_test_rows_loaded=0,
                  whole_window_seconds=ledger.get("elapsed_window_seconds"))
    write_json(OUT / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "summarize"))
    print(json.dumps(globals()[parser.parse_args().mode](), ensure_ascii=False), flush=True)
