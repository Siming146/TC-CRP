"""Narrow audit-check amendment for the CPU-only CIFAR10-DVS count probe."""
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

from snn_cuda.experiments import run_cifar10dvs_count_probe as original
from snn_cuda.experiments.run_cifar10dvs_full import fit_arm
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, load_tensor, read_json, save_tensor, sha, stage_lock, write_json,
)
from snn_cuda.tc_crp_core import TCCRPCore

OUT = original.OUT
SCRIPT = "snn_cuda/snn_cuda/experiments/resume_cifar10dvs_count_probe.py"
DOC = "docs/budget_tracking_v1/cifar10dvs_count_probe_amendment_20260926.md"
REUSE = ("first/seed_101", "count/seed_101")


def same_common_order(a: dict, b: dict) -> bool:
    x, y = a["order_hashes"], b["order_hashes"]
    n = min(len(x), len(y))
    return n > 0 and x[:n] == y[:n]


def freeze() -> dict:
    path = OUT / "amendment.json"
    if path.exists():
        raise RuntimeError("Amendment already frozen")
    protocol = read_json(OUT / "protocol.json")
    ledger = read_json(OUT / "ledger.json")
    if ledger["status"] != "failed" or "different training orders" not in ledger["failure"]:
        raise RuntimeError("The documented failure is not present")
    if set(ledger["cells"]) != set(REUSE) or ledger["validation"]:
        raise RuntimeError("Unexpected work was completed before the audit stop")
    if not same_common_order(ledger["cells"][REUSE[0]], ledger["cells"][REUSE[1]]):
        raise ArithmeticError("Shared epoch orders really differ")
    reused = {}
    for key in REUSE:
        dest = OUT / key
        final = load_tensor(dest / "final.pt")
        if final["status"] != "complete" or final["core"]["J"] != protocol["points"][-1]:
            raise RuntimeError("Incomplete reused fit: " + key)
        reused[key] = {name: sha(dest / name) for name in
                       ("final.pt", "result.json", *(f"budget_{j}.pt" for j in protocol["points"]))}
    result = dict(schema="cifar10dvs-count-probe-amendment-v1",
                  cause="audit compared full epoch-order lists although endpoints use different epochs",
                  correction="compare only common epoch-order prefix",
                  protocol_sha256=sha(OUT / "protocol.json"),
                  failed_ledger_sha256=sha(OUT / "ledger.json"), reused=reused,
                  source_sha256={SCRIPT: sha(REPO / SCRIPT), DOC: sha(REPO / DOC)},
                  no_validation_or_test_before_amendment=True)
    write_json(path, result)
    return result


def run() -> dict:
    amendment = read_json(OUT / "amendment.json")
    protocol = read_json(OUT / "protocol.json")
    if amendment["protocol_sha256"] != sha(OUT / "protocol.json"):
        raise RuntimeError("Frozen base protocol changed")
    if any(sha(REPO / path) != expected for path, expected in amendment["source_sha256"].items()):
        raise RuntimeError("Frozen amendment source changed")
    for key, files in amendment["reused"].items():
        if any(sha(OUT / key / name) != expected for name, expected in files.items()):
            raise RuntimeError("Reused completed cell changed: " + key)
    with stage_lock(OUT / "amended_stage.lock"):
        ledger_path = OUT / "ledger_amended.json"
        if ledger_path.exists():
            raise RuntimeError("Amended stage already started")
        started = time.time()
        deadline = started + protocol["max_run_seconds"]
        ledger = dict(status="running", started_at_unix=started,
                      amendment_sha256=sha(OUT / "amendment.json"), cells={}, validation={})
        for key in REUSE:
            ledger["cells"][key] = read_json(OUT / key / "result.json")
        write_json(ledger_path, ledger)
        try:
            torch.set_num_threads(1)
            first = load_tensor(original.FULL / "train.pt")
            count = load_tensor(OUT / "count.pt")
            ids = load_tensor(OUT / "indices.pt")
            if first["clip_names"] != count["clip_names"] or not torch.equal(first["y"], count["y"]):
                raise RuntimeError("Paired feature rows differ")
            fit_ids, val_ids = ids["train"], ids["validation"]
            x = {"first": first["x"], "count": count["x"]}
            y = first["y"]
            config = dict(classes=10, dim=2048, k=128, bound=10**9, batch=128,
                          epochs_max=20, points=protocol["points"])
            for seed in original.SEEDS:
                for encoder in original.ENCODERS:
                    key = f"{encoder}/seed_{seed}"
                    if key in REUSE:
                        continue
                    state = fit_arm("A", seed, x[encoder][fit_ids], y[fit_ids], config,
                                    OUT / key, amendment["protocol_sha256"], deadline)
                    cell = dict(status=state["status"], J=state["core"]["J"],
                                epochs=state["epochs"], samples_seen=state["samples_seen"],
                                vote_calls=state["vote_calls"],
                                elapsed_seconds=state["elapsed_seconds"],
                                order_hashes=state["order_hashes"])
                    if cell["status"] != "complete" or cell["J"] != protocol["points"][-1]:
                        raise RuntimeError("Incomplete cell: " + key)
                    write_json(OUT / key / "result.json", cell)
                    ledger["cells"][key] = cell
                    write_json(ledger_path, ledger)
                    print(json.dumps(dict(cell=key, J=cell["J"], epochs=cell["epochs"])), flush=True)
                if not same_common_order(ledger["cells"][f"first/seed_{seed}"],
                                         ledger["cells"][f"count/seed_{seed}"]):
                    raise ArithmeticError("Paired epoch orders differ within their common prefix")
            ledger["all_fitting_finished_at_unix"] = time.time()
            write_json(ledger_path, ledger)
            for seed in original.SEEDS:
                for encoder in original.ENCODERS:
                    key = f"{encoder}/seed_{seed}"
                    for point in protocol["points"]:
                        if time.time() >= deadline:
                            raise TimeoutError("Amended validation window expired")
                        checkpoint = OUT / key / f"budget_{point}.pt"
                        state = load_tensor(checkpoint)
                        core = TCCRPCore.from_state_dict(state["core"])
                        if core.J != point:
                            raise ArithmeticError("Checkpoint J differs")
                        metrics, pred = evaluate(x[encoder][val_ids], y[val_ids], core.W)
                        save_tensor(OUT / key / f"validation_{point}_predictions.pt",
                                    dict(predictions=pred, labels=y[val_ids], row_ids=val_ids))
                        write_json(OUT / key / f"validation_{point}.json",
                                   dict(metrics=metrics, checkpoint_sha256=sha(checkpoint),
                                        protocol_sha256=amendment["protocol_sha256"], point=point))
                        ledger["validation"][f"{key}/J_{point}"] = metrics["accuracy"]
                        write_json(ledger_path, ledger)
                        print(json.dumps(dict(validation=key, J=point,
                                              accuracy=metrics["accuracy"])), flush=True)
            result = original.summarize()
            ledger["status"] = "complete"
            return result
        except Exception as exc:
            ledger["status"] = "failed"
            ledger["failure"] = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            ledger["elapsed_window_seconds"] = time.time() - started
            write_json(ledger_path, ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run"))
    print(json.dumps(globals()[parser.parse_args().mode](), ensure_ascii=False), flush=True)
