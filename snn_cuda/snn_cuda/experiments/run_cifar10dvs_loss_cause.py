"""Frozen CPU development controls for CIFAR10-DVS accuracy-loss attribution."""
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

from snn_cuda.experiments.run_cifar10dvs_conv_frontend import (
    FULL, LocalConv, OUT as LEARNED, POINTS, PRIOR, SEEDS, embed_all,
    frozen_data, image_of, quantize,
)
from snn_cuda.experiments.run_cifar10dvs_full import fit_arm
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, save_tensor, sha, stage_lock, tensor_sha,
    write_json,
)
from snn_cuda.tc_crp_core import TCCRPCore

OUT = REPO / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_loss_cause_20260926"
SOURCE = "snn_cuda/snn_cuda/experiments/run_cifar10dvs_loss_cause.py"
DOC = "docs/budget_tracking_v1/cifar10dvs_loss_cause_protocol_20260926.md"
FEATURES = ("raw", "random_conv", "scrambled_conv", "learned_conv")
NEW_A = ("random_conv", "scrambled_conv")
FLOAT_EPOCHS = 100
FRONT_EPOCHS = 40
FRONT_BATCH = 128
FLOAT_BATCH = 128
LR = 0.001
DECAY = 0.0001
SPATIAL_SEED = 20260926
J = POINTS[-1]
LIMIT = 600


def fixed_artifacts() -> dict[str, Path]:
    paths = {"learned_front": LEARNED / "frontend.pt",
             "learned_train": LEARNED / "quantized_train.pt",
             "learned_validation": LEARNED / "quantized_validation.pt",
             "learned_ledger": LEARNED / "ledger.json",
             "indices": PRIOR / "indices.pt"}
    for seed in SEEDS:
        paths[f"raw_A_{seed}"] = PRIOR / "first" / f"seed_{seed}" / f"budget_{J}.pt"
        paths[f"learned_A_{seed}"] = LEARNED / "A" / f"seed_{seed}" / f"budget_{J}.pt"
    return paths


def freeze() -> dict:
    if (OUT / "protocol.json").exists():
        raise RuntimeError("Attribution protocol already frozen")
    frozen_data()
    learned = read_json(LEARNED / "ledger.json")
    if learned["status"] != "complete":
        raise RuntimeError("Previously trained conv frontend is incomplete")
    protocol = dict(
        schema="cifar10dvs-loss-cause-v1", train_rows=8100, validation_rows=900,
        representations=list(FEATURES), constrained_head_seeds=list(SEEDS),
        constrained_head_J=J, float_head_seed=101,
        float_head_epochs=FLOAT_EPOCHS, float_head_batch=FLOAT_BATCH,
        front_epochs=FRONT_EPOCHS, front_batch=FRONT_BATCH,
        lr=LR, weight_decay=DECAY, spatial_seed=SPATIAL_SEED,
        training_order="torch.randperm for each epoch with generator seed 101",
        quantization="train-only 99.9 percentile, clamp/round to int32 [0,1024]",
        max_cpu_seconds=LIMIT, test_rows_loaded=0,
        comparison="learned vs scrambled vs random conv A; float linear vs A within representation",
        source_train_sha256=sha(FULL / "train.pt"),
        test_cache_sha256=sha(FULL / "test.pt"),
        frozen_artifact_sha256={key: sha(path) for key, path in fixed_artifacts().items()},
        source_sha256={SOURCE: sha(REPO / SOURCE), DOC: sha(REPO / DOC),
                       "snn_cuda/snn_cuda/tc_crp_core.py": sha(REPO / "snn_cuda/snn_cuda/tc_crp_core.py"),
                       "snn_cuda/snn_cuda/experiments/run_cifar10dvs_full.py": sha(REPO / "snn_cuda/snn_cuda/experiments/run_cifar10dvs_full.py")},
    )
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protocol.json", protocol)
    return protocol


def check_frozen(protocol: dict) -> None:
    if sha(FULL / "train.pt") != protocol["source_train_sha256"]:
        raise RuntimeError("Training input changed")
    for key, path in fixed_artifacts().items():
        if sha(path) != protocol["frozen_artifact_sha256"][key]:
            raise RuntimeError("Frozen artifact changed: " + key)
    for path, digest in protocol["source_sha256"].items():
        if sha(REPO / path) != digest:
            raise RuntimeError("Frozen code or protocol changed: " + path)


def scramble(images: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    return images.flatten(2)[:, :, permutation].reshape(-1, 2, 32, 32)


def training_quantize(train: torch.Tensor, validation: torch.Tensor) -> tuple:
    if train.shape != (8100, 2048) or validation.shape != (900, 2048):
        raise ArithmeticError("Unexpected conv feature shape")
    rank = math.ceil(0.999 * train.numel())
    scale = float(torch.kthvalue(train.flatten(), rank).values)
    if scale <= 0 or not math.isfinite(scale):
        raise ArithmeticError("Convolution collapsed")
    return quantize(train, scale), quantize(validation, scale), scale


def float_fit(name: str, x: torch.Tensor, y: torch.Tensor, deadline: float) -> dict:
    torch.manual_seed(101)
    head = nn.Linear(2048, 10)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=DECAY)
    rng = torch.Generator().manual_seed(101)
    losses = []
    for epoch in range(1, FLOAT_EPOCHS + 1):
        if time.time() >= deadline:
            raise TimeoutError("Float-head training window expired")
        order = torch.randperm(len(y), generator=rng)
        total = 0.0
        for lo in range(0, len(y), FLOAT_BATCH):
            rows = order[lo:lo + FLOAT_BATCH]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(x[rows]), y[rows])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        losses.append(total / len(y))
        if epoch == 1 or epoch % 25 == 0:
            print(json.dumps(dict(float_head=name, epoch=epoch, train_loss=losses[-1])), flush=True)
    save_tensor(OUT / name / "float_head.pt",
                dict(state_dict=head.state_dict(), epochs=FLOAT_EPOCHS,
                     seed=101, input="activity" if name == "raw" else "quantized_feature_over_1024"))
    return dict(epochs=FLOAT_EPOCHS, first_loss=losses[0], final_loss=losses[-1],
                loss_curve=losses, checkpoint_sha256=sha(OUT / name / "float_head.pt"))


@torch.no_grad()
def float_evaluate(head_path: Path, x: torch.Tensor, y: torch.Tensor) -> tuple[dict, torch.Tensor]:
    head = nn.Linear(2048, 10).eval()
    head.load_state_dict(load_tensor(head_path)["state_dict"])
    scores = torch.cat([head(x[i:i + 512]) for i in range(0, len(x), 512)])
    maximum, pred = scores.max(1)
    pred[(scores == maximum[:, None]).sum(1) != 1] = -1
    metrics = dict(accuracy=float((pred == y).double().mean()), n=len(y),
                   correct=int((pred == y).sum()), ties=int((pred == -1).sum()),
                   prediction_sha256=tensor_sha(pred))
    return metrics, pred


def a_path(name: str, seed: int) -> Path:
    if name == "raw":
        return PRIOR / "first" / f"seed_{seed}" / f"budget_{J}.pt"
    if name == "learned_conv":
        return LEARNED / "A" / f"seed_{seed}" / f"budget_{J}.pt"
    return OUT / name / "A" / f"seed_{seed}" / f"budget_{J}.pt"


def run() -> dict:
    protocol = read_json(OUT / "protocol.json")
    check_frozen(protocol)
    with stage_lock(OUT / "stage.lock"):
        if (OUT / "ledger.json").exists():
            raise RuntimeError("Attribution development run already started")
        started = time.time()
        deadline = started + LIMIT
        ledger = dict(status="running", started_at_unix=started, stages={},
                      new_A={}, float_heads={}, validation={})
        write_json(OUT / "ledger.json", ledger)
        try:
            torch.set_num_threads(4)
            pack, tr, val = frozen_data()
            ytr, yv = pack["y"][tr], pack["y"][val]
            xtr, xv = pack["x"][tr], pack["x"][val]
            image_train, image_val = image_of(xtr), image_of(xv)
            q = {"raw": (xtr, xv)}
            learned_train = load_tensor(LEARNED / "quantized_train.pt")
            learned_val = load_tensor(LEARNED / "quantized_validation.pt")
            if (not torch.equal(learned_train["row_ids"], tr) or
                    not torch.equal(learned_val["row_ids"], val)):
                raise ArithmeticError("Learned conv row order changed")
            q["learned_conv"] = (learned_train["x"], learned_val["x"])

            torch.manual_seed(101)
            random_front = LocalConv().eval()
            with torch.no_grad():
                random_train = embed_all(random_front, image_train)
                random_val = embed_all(random_front, image_val)
            qtr, qv, scale = training_quantize(random_train, random_val)
            q["random_conv"] = (qtr, qv)
            save_tensor(OUT / "random_conv" / "frontend.pt",
                        dict(state_dict=random_front.state_dict(), seed=101,
                             trained=False))
            save_tensor(OUT / "random_conv" / "quantized_train.pt", dict(x=qtr, y=ytr, row_ids=tr))
            save_tensor(OUT / "random_conv" / "quantized_validation.pt", dict(x=qv, y=yv, row_ids=val))
            ledger["stages"]["random_conv"] = dict(scale=scale, trained=False)
            write_json(OUT / "ledger.json", ledger)

            permutation = torch.randperm(1024, generator=torch.Generator().manual_seed(SPATIAL_SEED))
            save_tensor(OUT / "spatial_permutation.pt", permutation)
            scrambled_train = scramble(image_train, permutation)
            scrambled_val = scramble(image_val, permutation)
            torch.manual_seed(101)
            scramble_front = LocalConv()
            optimizer = torch.optim.AdamW(scramble_front.parameters(), lr=LR, weight_decay=DECAY)
            rng = torch.Generator().manual_seed(101)
            front_losses = []
            for epoch in range(1, FRONT_EPOCHS + 1):
                if time.time() >= deadline:
                    raise TimeoutError("Scrambled conv training window expired")
                scramble_front.train()
                order = torch.randperm(len(ytr), generator=rng)
                total = 0.0
                for lo in range(0, len(ytr), FRONT_BATCH):
                    rows = order[lo:lo + FRONT_BATCH]
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(scramble_front(scrambled_train[rows]), ytr[rows])
                    loss.backward()
                    optimizer.step()
                    total += float(loss.detach()) * len(rows)
                front_losses.append(total / len(ytr))
                if epoch == 1 or epoch % 10 == 0:
                    print(json.dumps(dict(scrambled_front_epoch=epoch, train_loss=front_losses[-1])), flush=True)
                ledger["stages"]["scrambled_training_epoch"] = epoch
                write_json(OUT / "ledger.json", ledger)
            scramble_front.eval()
            save_tensor(OUT / "scrambled_conv" / "frontend.pt",
                        dict(state_dict=scramble_front.state_dict(), seed=101,
                             epochs=FRONT_EPOCHS, permutation_sha256=sha(OUT / "spatial_permutation.pt")))
            with torch.no_grad():
                scramble_embed_train = embed_all(scramble_front, scrambled_train)
                scramble_embed_val = embed_all(scramble_front, scrambled_val)
            qtr, qv, scale = training_quantize(scramble_embed_train, scramble_embed_val)
            q["scrambled_conv"] = (qtr, qv)
            save_tensor(OUT / "scrambled_conv" / "quantized_train.pt", dict(x=qtr, y=ytr, row_ids=tr))
            save_tensor(OUT / "scrambled_conv" / "quantized_validation.pt", dict(x=qv, y=yv, row_ids=val))
            ledger["stages"]["scrambled_conv"] = dict(scale=scale,
                first_train_loss=front_losses[0], final_train_loss=front_losses[-1],
                train_loss_curve=front_losses)
            write_json(OUT / "ledger.json", ledger)

            torch.set_num_threads(1)
            config = dict(classes=10, dim=2048, k=128, bound=10**9, batch=128,
                          epochs_max=20, points=list(POINTS))
            for name in NEW_A:
                for seed in SEEDS:
                    path = OUT / name / "A" / f"seed_{seed}"
                    state = fit_arm("A", seed, q[name][0], ytr, config, path,
                                    sha(OUT / "protocol.json"), deadline)
                    if state["status"] != "complete" or state["core"]["J"] != J:
                        raise RuntimeError(f"{name} A {seed} failed to reach J")
                    ledger["new_A"][f"{name}/{seed}"] = dict(J=state["core"]["J"],
                        epochs=state["epochs"], vote_calls=state["vote_calls"],
                        checkpoint_sha256=sha(a_path(name, seed)))
                    write_json(OUT / "ledger.json", ledger)
                    print(json.dumps(dict(A_feature=name, seed=seed, J=J,
                                          epochs=state["epochs"])), flush=True)

            torch.set_num_threads(4)
            float_x = {name: q[name][0].float() / 1024 for name in FEATURES}
            float_x["raw"] = image_train.flatten(1)
            float_v = {name: q[name][1].float() / 1024 for name in FEATURES}
            float_v["raw"] = image_val.flatten(1)
            for name in FEATURES:
                ledger["float_heads"][name] = float_fit(name, float_x[name], ytr, deadline)
                write_json(OUT / "ledger.json", ledger)
            ledger["all_training_finished_at_unix"] = time.time()
            write_json(OUT / "ledger.json", ledger)

            for name in FEATURES:
                metrics, pred = float_evaluate(OUT / name / "float_head.pt", float_v[name], yv)
                key = f"{name}/float_linear"
                save_tensor(OUT / name / "validation_float_predictions.pt",
                            dict(predictions=pred, labels=yv, row_ids=val))
                ledger["validation"][key] = metrics
                write_json(OUT / "ledger.json", ledger)
                print(json.dumps(dict(validation=key, accuracy=metrics["accuracy"])), flush=True)
                for seed in SEEDS:
                    path = a_path(name, seed)
                    state = load_tensor(path)
                    core = TCCRPCore.from_state_dict(state["core"])
                    core.check_invariants()
                    if core.J != J:
                        raise ArithmeticError("A checkpoint budget changed")
                    metrics, pred = evaluate(q[name][1], yv, core.W)
                    key = f"{name}/A/{seed}"
                    save_tensor(OUT / name / f"validation_A_{seed}_predictions.pt",
                                dict(predictions=pred, labels=yv, row_ids=val))
                    ledger["validation"][key] = metrics
                    write_json(OUT / "ledger.json", ledger)
                    print(json.dumps(dict(validation=key, accuracy=metrics["accuracy"])), flush=True)
            ledger["status"] = "complete"
            return summarize(ledger)
        except Exception as exc:
            ledger["status"] = "failed"
            ledger["failure"] = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            ledger["elapsed_seconds"] = time.time() - started
            write_json(OUT / "ledger.json", ledger)


def summarize(ledger: dict | None = None) -> dict:
    ledger = ledger or read_json(OUT / "ledger.json")
    if ledger["status"] != "complete":
        raise RuntimeError("Development controls incomplete")
    rows = {}
    for name in FEATURES:
        heads = [ledger["validation"][f"{name}/A/{seed}"]["accuracy"] for seed in SEEDS]
        rows[name] = dict(A_by_seed=dict(zip(map(str, SEEDS), heads)),
                          A_mean=sum(heads) / len(heads),
                          float_linear=ledger["validation"][f"{name}/float_linear"]["accuracy"])
    result = dict(schema="cifar10dvs-loss-cause-dev-v1", rows=rows,
                  test_rows_loaded=0, all_training_finished_at_unix=ledger["all_training_finished_at_unix"])
    write_json(OUT / "development_summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "summarize"))
    print(json.dumps(globals()[parser.parse_args().mode](), ensure_ascii=False), flush=True)
