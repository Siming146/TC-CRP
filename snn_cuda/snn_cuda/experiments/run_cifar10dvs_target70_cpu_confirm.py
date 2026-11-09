"""CPU-only fixed-20-epoch confirmation of the saved event-volume frontend."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[3]
for candidate in (ROOT, ROOT / "snn_cuda"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from snn_cuda.experiments.run_cifar10dvs_full import fit_arm
from snn_cuda.experiments.run_equal_j_confirmation import (
    evaluate, read_json, save_tensor, sha, stage_lock, write_json,
)
from snn_cuda.tc_crp_core import TCCRPCore

SOURCE = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_target70_20260926/epoch_40"
OUT = ROOT / "snn_cuda/runs/budget_tracking_v1/cifar10dvs_target70_cpu_confirm_20260926"
DOC = ROOT / "docs/budget_tracking_v1/cifar10dvs_target70_cpu_confirm_protocol_20260926.md"
FIRST = SOURCE / "A/seed_101/final.pt"
SEEDS = (101, 211, 307)
EPOCHS = 20
K = 128
BATCH = 128
CAPACITY = 2 * K * 10 * math.ceil(8100 / BATCH) * EPOCHS
IMPOSSIBLE_TARGET = CAPACITY + 2


def trusted_pack(path):
    # The first pilot saved row indices as NumPy arrays. These are local files
    # created by this repository; PyTorch weights_only cannot decode them.
    return torch.load(path, map_location="cpu", weights_only=False)


def prepare():
    if (OUT / "protocol.json").exists():
        raise RuntimeError("CPU confirmation protocol already frozen")
    train = trusted_pack(SOURCE / "features_train.pt")
    val = trusted_pack(SOURCE / "features_validation.pt")
    first = torch.load(FIRST, map_location="cpu", weights_only=True)
    if (train["x"].shape != (8100, 2048) or val["x"].shape != (900, 2048) or
            train["x"].dtype != torch.int32 or val["x"].dtype != torch.int32 or
            first["epochs"] != EPOCHS or first["seed"] != 101):
        raise RuntimeError("Unexpected source checkpoint or feature identity")
    protocol = dict(schema="cifar10dvs-target70-cpu-confirm-v1", test_evaluations=0,
                    source_train_sha256=sha(SOURCE / "features_train.pt"),
                    source_validation_sha256=sha(SOURCE / "features_validation.pt"),
                    source_frontend_sha256=sha(SOURCE / "frontend.pt"),
                    source_seed101_sha256=sha(FIRST),
                    source_code_sha256=sha(Path(__file__)), document_sha256=sha(DOC),
                    seeds=list(SEEDS), reused_seed=101, new_seeds=[211, 307],
                    epochs=EPOCHS, batch=BATCH, k=K, bound=10**9,
                    impossible_target=IMPOSSIBLE_TARGET, max_wall_seconds=600,
                    note="Fixed 20 epochs; actual J is descriptive, not an equal-J endpoint")
    write_json(OUT / "protocol.json", protocol)
    return dict(protocol_sha256=sha(OUT / "protocol.json"), impossible_target=IMPOSSIBLE_TARGET)


def run():
    protocol = read_json(OUT / "protocol.json")
    if (sha(Path(__file__)) != protocol["source_code_sha256"] or sha(DOC) != protocol["document_sha256"] or
            sha(SOURCE / "features_train.pt") != protocol["source_train_sha256"] or
            sha(SOURCE / "features_validation.pt") != protocol["source_validation_sha256"] or
            sha(SOURCE / "frontend.pt") != protocol["source_frontend_sha256"] or
            sha(FIRST) != protocol["source_seed101_sha256"]):
        raise RuntimeError("Frozen confirmation source changed")
    with stage_lock(OUT / "stage.lock"):
        if (OUT / "ledger.json").exists():
            raise RuntimeError("CPU confirmation already started")
        started = time.time()
        deadline = started + protocol["max_wall_seconds"]
        ledger = dict(status="running", started_at_unix=started, training={})
        write_json(OUT / "ledger.json", ledger)
        try:
            torch.set_num_threads(4)
            train = trusted_pack(SOURCE / "features_train.pt")
            val = trusted_pack(SOURCE / "features_validation.pt")
            states = {101: torch.load(FIRST, map_location="cpu", weights_only=True)}
            config = dict(classes=10, dim=2048, k=K, bound=10**9,
                          batch=BATCH, epochs_max=EPOCHS,
                          points=[IMPOSSIBLE_TARGET])
            for seed in (211, 307):
                state = fit_arm("A", seed, train["x"], train["y"], config,
                                OUT / f"A/seed_{seed}", sha(OUT / "protocol.json"), deadline)
                if state["status"] != "not_reached" or state["epochs"] != EPOCHS:
                    raise RuntimeError(f"Fixed-epoch A training incomplete for seed {seed}")
                states[seed] = state
                ledger["training"][str(seed)] = dict(J=state["core"]["J"],
                                                     epochs=state["epochs"],
                                                     samples_seen=state["samples_seen"])
                write_json(OUT / "ledger.json", ledger)
            rows = {}
            for seed in SEEDS:
                core = TCCRPCore.from_state_dict(states[seed]["core"])
                core.check_invariants()
                metrics, pred = evaluate(val["x"], val["y"], core.W)
                save_tensor(OUT / f"A/seed_{seed}/validation_predictions.pt",
                            dict(predictions=pred, labels=val["y"],
                                 row_ids=torch.as_tensor(val["rows"])))
                rows[str(seed)] = dict(accuracy=metrics["accuracy"],
                                      correct=metrics["correct"],
                                      prediction_sha256=metrics["prediction_sha256"],
                                      J=core.J, epochs=states[seed]["epochs"],
                                      samples_seen=states[seed]["samples_seen"],
                                      checkpoint_sha256=sha(FIRST if seed == 101 else OUT / f"A/seed_{seed}/final.pt"))
            result = dict(protocol_sha256=sha(OUT / "protocol.json"),
                          rows=rows, mean_accuracy=sum(v["accuracy"] for v in rows.values()) / len(rows),
                          minimum_accuracy=min(v["accuracy"] for v in rows.values()),
                          maximum_accuracy=max(v["accuracy"] for v in rows.values()),
                          test_evaluations=0, elapsed_seconds=time.time() - started)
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
