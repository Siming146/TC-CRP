"""One locked test evaluation of the fixed CIFAR10-DVS conv plus A hybrid."""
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

from snn_cuda.experiments.run_cifar10dvs_conv_frontend import (
    LocalConv, OUT as DEV, PRIOR, QUANTILE, SEEDS, frontend_predictions,
    image_of, quantize,
)
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, save_tensor, sha, stage_lock, write_json,
)
from snn_cuda.tc_crp_core import TCCRPCore

FULL = REPO / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_full_20260925"
OUT = REPO / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_conv_holdout_20260926"
SOURCE = "snn_cuda/snn_cuda/experiments/run_cifar10dvs_conv_holdout.py"
DOC = "docs/budget_tracking_v1/cifar10dvs_conv_holdout_protocol_20260926.md"
J = 1_966_080


def checkpoint_paths() -> dict[str, Path]:
    paths = {"frontend": DEV / "frontend.pt",
             "dev_summary": DEV / "summary.json",
             "dev_ledger": DEV / "ledger.json"}
    for seed in SEEDS:
        paths[f"conv_A_{seed}"] = DEV / "A" / f"seed_{seed}" / f"budget_{J}.pt"
        paths[f"raw_A_{seed}"] = PRIOR / "first" / f"seed_{seed}" / f"budget_{J}.pt"
    return paths


def freeze() -> dict:
    if (OUT / "protocol.json").exists():
        raise RuntimeError("Holdout protocol already frozen")
    dev_summary = read_json(DEV / "summary.json")
    dev_ledger = read_json(DEV / "ledger.json")
    if not dev_summary["complete"] or dev_ledger["status"] != "complete":
        raise RuntimeError("Development stage is not complete")
    scale = dev_ledger["quantization"]["scale"]
    if QUANTILE != 0.999 or scale != 8.960559844970703:
        raise RuntimeError("Frozen train-only scale changed")
    protocol = dict(schema="cifar10dvs-conv-holdout-v1", test_rows_expected=1000,
                    seeds=list(SEEDS), J=J, quantization_scale=scale,
                    evaluations=["frontend_float", "conv_A_101", "conv_A_211",
                                 "conv_A_307", "raw_A_101", "raw_A_211", "raw_A_307"],
                    test_cache_sha256=sha(FULL / "test.pt"),
                    source_sha256={SOURCE: sha(REPO / SOURCE), DOC: sha(REPO / DOC)},
                    frozen_artifact_sha256={key: sha(path) for key, path in checkpoint_paths().items()},
                    no_retraining=True, no_test_based_selection=True,
                    claim_boundary="hybrid model; only A head has constrained unit updates")
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protocol.json", protocol)
    return protocol


def run() -> dict:
    protocol = read_json(OUT / "protocol.json")
    if any(sha(REPO / path) != digest for path, digest in protocol["source_sha256"].items()):
        raise RuntimeError("Frozen test code or protocol changed")
    if sha(FULL / "test.pt") != protocol["test_cache_sha256"]:
        raise RuntimeError("Historical test cache changed")
    if any(sha(checkpoint_paths()[name]) != digest for name, digest in
           protocol["frozen_artifact_sha256"].items()):
        raise RuntimeError("Frozen model or development record changed")
    with stage_lock(OUT / "stage.lock"):
        if (OUT / "ledger.json").exists():
            raise RuntimeError("Holdout evaluation has already started")
        started = time.time()
        ledger = dict(status="running", started_at_unix=started,
                      test_cache_sha256=protocol["test_cache_sha256"], evaluations={})
        write_json(OUT / "ledger.json", ledger)
        try:
            torch.set_num_threads(4)
            test = load_tensor(FULL / "test.pt")
            x, y = test["x"], test["y"]
            if (x.dtype != torch.int32 or x.shape != (1000, 2048) or y.shape != (1000,) or
                    not torch.equal(torch.bincount(y, minlength=10), torch.full((10,), 100))):
                raise RuntimeError("Unexpected historical test identity")
            front_payload = load_tensor(DEV / "frontend.pt")
            front = LocalConv().eval()
            front.load_state_dict(front_payload["state_dict"])
            image = image_of(x)
            pred_front = frontend_predictions(front, image)
            save_tensor(OUT / "frontend_float_predictions.pt",
                        dict(predictions=pred_front, labels=y))
            ledger["evaluations"]["frontend_float"] = dict(
                correct=int((pred_front == y).sum()), accuracy=float((pred_front == y).double().mean()),
                ties=int((pred_front == -1).sum()), checkpoint_sha256=sha(DEV / "frontend.pt"))
            write_json(OUT / "ledger.json", ledger)
            with torch.no_grad():
                embedding = torch.cat([front.embedding(image[lo:lo + 256])
                                       for lo in range(0, len(image), 256)])
            qtest = quantize(embedding, protocol["quantization_scale"])
            save_tensor(OUT / "quantized_test.pt", dict(x=qtest, y=y))
            ledger["quantized_test_sha256"] = sha(OUT / "quantized_test.pt")
            for seed in SEEDS:
                for kind, features, path in (
                    ("conv", qtest, checkpoint_paths()[f"conv_A_{seed}"]),
                    ("raw", x, checkpoint_paths()[f"raw_A_{seed}"]),
                ):
                    state = load_tensor(path)
                    core = TCCRPCore.from_state_dict(state["core"])
                    core.check_invariants()
                    if core.J != J or core.config["method"] != "A":
                        raise ArithmeticError("Fixed A checkpoint identity changed")
                    metrics, pred = evaluate(features, y, core.W)
                    key = f"{kind}_A_{seed}"
                    save_tensor(OUT / f"{key}_predictions.pt", dict(predictions=pred, labels=y))
                    ledger["evaluations"][key] = dict(metrics, checkpoint_sha256=sha(path))
                    write_json(OUT / "ledger.json", ledger)
            ledger["status"] = "complete"
            ledger["elapsed_seconds"] = time.time() - started
            write_json(OUT / "ledger.json", ledger)
            return summarize()
        except Exception as exc:
            ledger["status"] = "failed"
            ledger["failure"] = type(exc).__name__ + ": " + str(exc)
            ledger["elapsed_seconds"] = time.time() - started
            write_json(OUT / "ledger.json", ledger)
            raise


def summarize() -> dict:
    ledger = read_json(OUT / "ledger.json")
    if ledger["status"] != "complete":
        raise RuntimeError("Holdout evaluation incomplete")
    rows = {}
    for seed in SEEDS:
        conv = ledger["evaluations"][f"conv_A_{seed}"]["accuracy"]
        raw = ledger["evaluations"][f"raw_A_{seed}"]["accuracy"]
        rows[str(seed)] = dict(conv_A=conv, raw_A=raw, difference=conv - raw)
    result = dict(schema="cifar10dvs-conv-holdout-v1", test_rows=1000,
                  frontend_float=ledger["evaluations"]["frontend_float"]["accuracy"],
                  rows=rows,
                  mean_conv_A=sum(row["conv_A"] for row in rows.values()) / len(rows),
                  mean_raw_A=sum(row["raw_A"] for row in rows.values()) / len(rows),
                  mean_paired_difference=sum(row["difference"] for row in rows.values()) / len(rows),
                  no_retraining=True)
    write_json(OUT / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "summarize"))
    print(json.dumps(globals()[parser.parse_args().mode](), ensure_ascii=False), flush=True)
