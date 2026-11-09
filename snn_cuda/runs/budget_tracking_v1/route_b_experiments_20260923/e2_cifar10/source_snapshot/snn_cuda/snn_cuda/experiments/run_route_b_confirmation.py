"""Route-B confirmation runner: E1 temperature spectrum, E2 CIFAR-10,
E3 tight weight bound, E4 new seeds, E5 longer budget.

One configuration-driven entry point covers all five experiments. Each
experiment has its own frozen protocol, output directory, ledger and approval
check against the single route-B budget approved by the user on 2026-09-23
(single RTX 4050, at most 14400 seconds of wall clock and 164 training cells in
total).

Modes:

    --experiment e1 --prepare      verify caches and freeze protocol.json
    --experiment e1 --run          require approval, then run the queue
    --experiment e1 --summarize    aggregate saved artifacts (no new evaluation)
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch

from snn_cuda.route_b_core import RouteBCore, advance_to_next_point, tensor_sha
from snn_cuda.experiments.run_publication_v22 import vote_batch as legacy_vote

REPO = Path(__file__).resolve().parents[3]
STAGE = "route_b_experiments_20260923"
RUNS = REPO / "snn_cuda/runs/budget_tracking_v1" / STAGE
EQUAL_J = REPO / "snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922"
CIFAR_DIR = RUNS / "inventory"

BOUND_LARGE = 10**9
RESERVE_SECONDS = 30
TOTAL_WALL_SECONDS = 14400
TOTAL_CELLS = 164

# ---------------------------------------------------------------- experiments
EXPERIMENTS = {
    "e1": {
        "name": "e1_temperature_spectrum",
        "datasets": ("mnist", "fmnist"),
        "methods": ("TAU",),
        "taus": (0.01, 0.1, 1.0, 10.0, 100.0),
        "bounds": (BOUND_LARGE,),
        "seeds": (101, 211, 307),
        "points": (12748800,),
        "max_cells": 30,
        "max_wall_seconds": 1800,
        "epochs_max": 20,
        "purpose": ("Does accuracy fall monotonically as the coordinate rule is "
                    "interpolated from ranked (tau -> 0) to uniform (tau -> infinity)?"),
    },
    "e2": {
        "name": "e2_cifar10",
        "datasets": ("cifar10",),
        "methods": ("A", "CUM", "H2", "RAND"),
        "taus": (None,),
        "bounds": (BOUND_LARGE,),
        "seeds": (101, 211, 307),
        "points": (3187200, 6374400, 12748800),
        "max_cells": 12,
        "max_wall_seconds": 2700,
        "epochs_max": 20,
        "purpose": ("Do the ranked/memory/random differences of the image tasks "
                    "reappear on a harder TTFS-encoded task?"),
    },
    "e3": {
        "name": "e3_tight_bound",
        "datasets": ("mnist", "fmnist"),
        "methods": ("A", "CUM", "H2"),
        "taus": (None,),
        "bounds": (16, 64, 256),
        "seeds": (101, 211, 307),
        "points": (320000,),
        "max_cells": 54,
        "max_wall_seconds": 1800,
        "epochs_max": 20,
        "purpose": ("With the bound actually binding, does reachability of the "
                    "budget change, and does the H2 subtraction help more than "
                    "pure accumulation?"),
    },
    "e4": {
        "name": "e4_new_seeds",
        "datasets": ("mnist", "fmnist"),
        "methods": ("A", "CUM", "H2"),
        "taus": (None,),
        "bounds": (BOUND_LARGE,),
        "seeds": (607, 709, 811, 907, 1009),
        "points": (3187200, 6374400, 12748800),
        "max_cells": 30,
        "max_wall_seconds": 1800,
        "epochs_max": 20,
        "purpose": ("Five fresh seeds narrow the paired intervals, so the memory "
                    "contrasts can be stated as exclusions instead of null results."),
    },
    "e5": {
        "name": "e5_longer_budget",
        "datasets": ("mnist", "fmnist"),
        "methods": ("A", "CUM", "H2"),
        "taus": (None,),
        "bounds": (BOUND_LARGE,),
        "seeds": (101, 211, 307),
        "points": (3187200, 6374400, 12748800, 19123200),
        "max_cells": 18,
        "max_wall_seconds": 3600,
        "epochs_max": 20,
        "purpose": ("Extend the budget axis to twice the historical endpoint to "
                    "see whether the shrinking advantage is saturation or drift."),
    },
}

SOURCES = (
    "snn_cuda/snn_cuda/tc_crp_core.py",
    "snn_cuda/snn_cuda/pairing.py",
    "snn_cuda/snn_cuda/random_pair_control_core.py",
    "snn_cuda/snn_cuda/route_b_core.py",
    "snn_cuda/snn_cuda/experiments/run_publication_v22.py",
    "snn_cuda/snn_cuda/experiments/run_route_b_confirmation.py",
    "snn_cuda/tests/test_route_b_core.py",
    "snn_cuda/tools/prepare_route_b_caches.py",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def save_tensor(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def load_tensor(path):
    return torch.load(str(path), map_location="cpu", weights_only=True)


def experiment_dir(experiment: str) -> Path:
    return RUNS / EXPERIMENTS[experiment]["name"]


def cells(experiment: str):
    config = EXPERIMENTS[experiment]
    out = []
    for method in config["methods"]:
        for tau in config["taus"]:
            for bound in config["bounds"]:
                for dataset in config["datasets"]:
                    for seed in config["seeds"]:
                        out.append(dict(method=method, tau=tau, bound=bound,
                                        dataset=dataset, seed=seed))
    return out


def cell_key(cell) -> str:
    parts = [cell["method"]]
    if cell["tau"] is not None:
        parts.append("tau_%g" % cell["tau"])
    if cell["bound"] != BOUND_LARGE:
        parts.append("bound_%d" % cell["bound"])
    parts.append(cell["dataset"])
    parts.append("seed_%d" % cell["seed"])
    return "/".join(parts)


def pair_seed_for(seed: int) -> int:
    return 1000003 + int(seed)


# --------------------------------------------------------------------- caches
def cache_records(experiment: str):
    """Feature caches used by this experiment, with their frozen identities."""
    if experiment == "e2":
        candidates = sorted(CIFAR_DIR.glob("cifar10_ttfs_n*.pt"))
        if not candidates:
            raise RuntimeError("CIFAR-10 cache missing; run prepare_route_b_caches.py first")
        path = candidates[0]
        record = read_json(path.with_suffix(".identity.json"))
        if record["sha256"] != sha(path):
            raise RuntimeError("CIFAR-10 cache changed")
        identity = dict(record)
        identity["dataset"] = record["metadata"]["dataset"]
        identity["pool_size"] = identity["metadata"]["n_train_pool"]
        identity["val_size"] = 5000
        identity["classes"] = 10
        identity["dim"] = identity["metadata"]["dim"]
        return [identity]
    frozen = read_json(EQUAL_J / "protocol.json")["cache_records"]
    out = []
    for record in frozen:
        identity = dict(record)
        identity["pool_size"] = 59000
        identity["val_size"] = 5900
        identity["classes"] = 10
        identity["dim"] = 784
        out.append(identity)
    for record in out:
        path = REPO / record["path"]
        if sha(path) != record["sha256"]:
            raise RuntimeError("frozen image cache changed: " + record["dataset"])
    return out


def prepare(experiment: str):
    config = EXPERIMENTS[experiment]
    records = cache_records(experiment)
    queue = cells(experiment)
    if len(queue) != config["max_cells"]:
        raise RuntimeError("cell count %d does not match the frozen max_cells %d"
                           % (len(queue), config["max_cells"]))
    protocol = {
        "schema": "tc-crp-routeb-v1",
        "experiment": experiment,
        "name": config["name"],
        "purpose": config["purpose"],
        "datasets": list(config["datasets"]),
        "methods": list(config["methods"]),
        "taus": [None if t is None else float(t) for t in config["taus"]],
        "bounds": list(config["bounds"]),
        "seeds": list(config["seeds"]),
        "points": list(config["points"]),
        "classes": {r["dataset"]: r["classes"] for r in records},
        "dim": {r["dataset"]: r["dim"] for r in records},
        "batch": 128, "k": 128, "margin": 1, "epochs_max": config["epochs_max"],
        "val_size": {r["dataset"]: r["val_size"] for r in records},
        "pool_size": {r["dataset"]: r["pool_size"] for r in records},
        "split": "CPU randperm(pool) seeded by the run seed; first val_size indices held out",
        "order": "independent CPU generator with the same run seed; fresh randperm each epoch",
        "initialization": "zero W and memory; no hidden layer; no centering",
        "pair_seed_rule": "1000003 + run seed for every stochastic selector",
        "temperature_rule": ("logits = g / (tau * max|g| + 1e-12); positive endpoints are the "
                             "Gumbel-top-k of logits, negative endpoints the Gumbel-top-k of "
                             "-logits restricted to the remaining coordinates"),
        "primary": "official test accuracy at the largest budget point of the experiment",
        "validation": "every listed point is evaluated on the held-out split; no selection",
        "max_cells": config["max_cells"],
        "max_wall_seconds": config["max_wall_seconds"],
        "shutdown_reserve_seconds": RESERVE_SECONDS,
        "device": "single RTX 4050; CUDA float64 scores, frozen CPU integer update core",
        "run_order": [cell_key(c) for c in queue],
        "queue": queue,
        "cache_records": records,
        "source_sha256": {p: sha(REPO / p) for p in SOURCES},
        "budget": {"total_wall_seconds": TOTAL_WALL_SECONDS, "total_cells": TOTAL_CELLS},
    }
    out = experiment_dir(experiment)
    path = out / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise RuntimeError("protocol already frozen with different contents")
    if not path.exists():
        write_json(path, protocol)
        for relative in SOURCES:
            destination = out / "source_snapshot" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((REPO / relative).read_bytes())
    return protocol


def require_approval(protocol):
    path = RUNS / "approval.json"
    if not path.exists():
        raise RuntimeError("no route-B approval recorded")
    approval = read_json(path)
    expected = {"approved": True, "total_wall_seconds": TOTAL_WALL_SECONDS,
                "total_cells": TOTAL_CELLS}
    if any(approval.get(k) != v for k, v in expected.items()):
        raise RuntimeError("route-B approval does not match the frozen budget")
    if approval.get("experiments", {}).get(protocol["experiment"], {}).get("max_wall_seconds") != protocol["max_wall_seconds"]:
        raise RuntimeError("approval does not cover this experiment window")
    for relative, digest in protocol["source_sha256"].items():
        if sha(REPO / relative) != digest:
            raise RuntimeError("source changed after protocol freeze: " + relative)
    return approval


def host_gpu_gate():
    release = read_json(REPO / "snn_cuda/runs/budget_tracking_v1/v24_release.json")
    if not release.get("completed") or not release.get("no_more_gpu_jobs"):
        raise RuntimeError("V2.4 executor release is absent")
    names = ("run_accuracy_efficiency", "run_p1p2.sh", "watch_cut_tet.sh",
             "run_route_b_confirmation")
    if os.name == "nt":
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"],
            text=True, timeout=60)
        entries = json.loads(raw)
        entries = entries if isinstance(entries, list) else [entries]
        busy = [str(p["ProcessId"]) for p in entries
                if any(n in (p.get("CommandLine") or "") for n in names) and p["ProcessId"] != os.getpid()]
    else:
        raw = subprocess.check_output(["ps", "-eo", "pid=,ppid=,args="], text=True, timeout=60)
        parent = str(os.getppid())
        busy = []
        for line in raw.splitlines():
            parts = line.split(None, 2)
            if len(parts) < 3:
                continue
            pid, ppid, args = parts
            if pid == str(os.getpid()) or pid == parent:
                continue
            if any(n in args for n in names):
                busy.append(pid)
    if busy:
        raise RuntimeError("competing compute present, PIDs: " + ",".join(busy))
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=60).strip()
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True, timeout=60).strip()
    rows = gpu.splitlines()
    if len(rows) != 1 or "4050" not in gpu or int(rows[0].rsplit(",", 1)[1]) > 1024 or apps:
        raise RuntimeError("expected one idle RTX 4050")
    return {"gpu": gpu, "checked_at_unix": time.time(), "no_competing_compute_apps": True}


@contextmanager
def stage_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0, 2)
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def check_deadline(deadline, reserve_seconds=RESERVE_SECONDS, clock=time.time):
    if clock() >= deadline - reserve_seconds:
        raise RuntimeError("original wall-clock window exhausted")


def claim_test_receipt(ledger, key):
    existing = ledger.setdefault("test_receipts", {}).get(key)
    if existing is None:
        ledger["test_receipts"][key] = "started"
        return "started"
    if existing != "complete":
        raise RuntimeError("interrupted test call requires audit")
    return "complete"


# ------------------------------------------------------------------- training
def load_split(protocol, dataset, seed, device):
    record = next(r for r in protocol["cache_records"] if r["dataset"] == dataset)
    pack = load_tensor(REPO / record["path"])
    x, y = pack["f_all"], pack["y_all"].long()
    del pack
    meta = record["metadata"]
    if (tensor_sha(x) != meta["feat_sha"] or tensor_sha(y) != meta["label_sha"]
            or int(y.min()) < 0 or int(y.max()) >= protocol["classes"][dataset]):
        raise RuntimeError("training identity mismatch for " + dataset)
    pool, val_size = len(y), protocol["val_size"][dataset]
    permutation = torch.randperm(pool, generator=torch.Generator().manual_seed(seed))
    vi, ti = permutation[:val_size], permutation[val_size:]
    identity = {"dataset": dataset, "seed": seed, "cache_sha256": record["sha256"],
                "split_sha256": tensor_sha(permutation), "train_ids_sha256": tensor_sha(ti),
                "val_ids_sha256": tensor_sha(vi), "N_train": len(ti), "N_val": len(vi)}
    return x[ti].to(device), y[ti].to(device), x[vi].to(device), y[vi].to(device), ti, vi, identity


def evaluate(x, y, w):
    predictions = []
    with torch.no_grad():
        for lo in range(0, len(y), 1024):
            scores = x[lo:lo + 1024].double() @ w.to(x.device).double().t()
            maximum, pred = scores.max(1)
            pred[(scores == maximum[:, None]).sum(1) != 1] = -1
            predictions.append(pred.cpu())
    pred = torch.cat(predictions)
    return {"accuracy": float((pred == y.cpu()).double().mean()),
            "n": len(y), "correct": int((pred == y.cpu()).sum()),
            "ties": int((pred == -1).sum()), "prediction_sha256": tensor_sha(pred)}, pred


def weight_summary(core):
    weights = core.W.to(torch.int64)
    row_l1 = weights.abs().sum(1)
    return {"max_abs_W": int(weights.abs().max()), "bound": int(core.config["bound"]),
            "coordinates_at_bound": int((weights.abs() == core.config["bound"]).sum()),
            "W_l1": int(weights.abs().sum()), "row_L1_max": int(row_l1.max()),
            "row_sums_zero": bool((weights.sum(1) == 0).all()),
            "stats": dict(core.stats)}


def one_run(cell, protocol, dest, deadline, clock=time.time):
    dataset = cell["dataset"]
    x, y, xv, yv, ti, vi, identity = load_split(protocol, dataset, cell["seed"], "cuda")
    save_tensor(dest / "split_ids.pt", {"train": ti, "validation": vi})
    (dest / "cell.json").write_text(json.dumps(cell, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    identity = dict(identity, method=cell["method"], tau=cell["tau"], bound=cell["bound"])
    core = RouteBCore(cell["method"], protocol["classes"][dataset], protocol["dim"][dataset],
                      protocol["k"], bound=cell["bound"], tau=cell["tau"],
                      pair_seed=(pair_seed_for(cell["seed"])
                                 if cell["method"] in ("RAND", "TAU") else None))
    config = dict(classes=protocol["classes"][dataset], dim=protocol["dim"][dataset],
                  k=protocol["k"], bound=cell["bound"], batch=protocol["batch"],
                  epochs_max=protocol["epochs_max"], points=protocol["points"],
                  deadline=deadline, reserve_seconds=RESERVE_SECONDS,
                  evaluate_metric="validation")
    order_generator = torch.Generator().manual_seed(cell["seed"])
    state = dict(identity=identity, protocol_sha256=sha(experiment_dir(protocol["experiment"]) / "protocol.json"),
                 epoch=0, cursor=0, perm=None, samples_seen=0, order_hashes=[], metrics=[],
                 vote_calls=0, elapsed_seconds=0.0)
    start = clock()

    def persist(path=None, predictions=None):
        core.check_invariants()
        state["core"] = core.state_dict()
        state["order_rng"] = order_generator.get_state()
        state["elapsed_seconds"] = max(0, clock() - start)
        payload = dict(state)
        if predictions is not None:
            payload["predictions"] = predictions
        save_tensor(path or dest / "resume.pt", payload)

    while True:
        status, state = advance_to_next_point(core, order_generator, x, y, config, state,
                                              lambda xb, yb, w: legacy_vote(xb, yb, w.to(xb.device), margin=1)[0].cpu(),
                                              clock)
        if status != "checkpoint":
            persist()
            return status, core, state
        target = config["points"][len(state["metrics"])]
        if clock() >= deadline - RESERVE_SECONDS:
            persist()
            return "wallclock_stop", core, state
        metrics, predictions = evaluate(xv, yv, core.W)
        state["metrics"].append(dict(J=target, validation=metrics,
                                     samples_seen=state["samples_seen"], epoch=state["epoch"],
                                     weight_sha256=tensor_sha(core.W),
                                     partial_batch=core.pending is not None,
                                     weight_summary=weight_summary(core)))
        persist(dest / ("budget_" + str(target) + ".pt"), predictions)
        persist()
        if len(state["metrics"]) >= len(config["points"]):
            return "complete", core, state


def run_experiment(experiment: str, clock=time.time):
    protocol = read_json(experiment_dir(experiment) / "protocol.json")
    require_approval(protocol)
    out = experiment_dir(experiment)
    with stage_lock(out / "stage.lock"):
        ledger_path = out / "ledger.json"
        ledger = read_json(ledger_path) if ledger_path.exists() else {
            "started_at_unix": clock(), "status": "running", "cells": {}, "test_receipts": {}}
        if ledger["status"] in ("complete", "failed", "not_reached", "wallclock_stop"):
            raise RuntimeError("stage closed; no automatic restart")
        deadline = ledger["started_at_unix"] + protocol["max_wall_seconds"]
        check_deadline(deadline, RESERVE_SECONDS, clock)
        write_json(ledger_path, ledger)
        planned_seconds = ledger["started_at_unix"] + 0  # window starts at ledger creation
        try:
            gate = host_gpu_gate()
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            if not torch.cuda.is_available() or "4050" not in torch.cuda.get_device_name(0):
                raise RuntimeError("approved CUDA device unavailable")
            gate["environment"] = {"torch": str(torch.__version__), "python": sys.version,
                                   "platform": platform.platform(), "cuda": torch.version.cuda}
            write_json(out / "preflight.json", gate)
            ph = sha(out / "protocol.json")
            for cell in protocol["queue"]:
                key = cell_key(cell)
                dest = out / key
                if ledger["cells"].get(key, {}).get("status") == "complete":
                    continue
                if clock() >= deadline - RESERVE_SECONDS:
                    ledger["status"] = "wallclock_stop"
                    return
                ledger["cells"][key] = {"status": "running"}
                write_json(ledger_path, ledger)
                status, core, state = one_run(cell, protocol, dest, deadline, clock)
                torch.cuda.synchronize()
                write_json(dest / "result.json", {
                    "status": status, "cell": cell, "J": core.J, "protocol_sha256": ph,
                    "identity": state["identity"], "metrics": state["metrics"],
                    "samples_seen": state["samples_seen"], "vote_calls": state["vote_calls"],
                    "order_hashes": state["order_hashes"], "elapsed_seconds": state["elapsed_seconds"],
                    "test_calls_in_training": 0, "weight_summary": weight_summary(core),
                    "integer_rowsum_bound_budget_checks_passed": True})
                ledger["cells"][key] = {"status": status, "J": core.J}
                write_json(ledger_path, ledger)
                print(json.dumps({"cell": key, "status": status, "J": core.J}), flush=True)
                del core, state
                if status != "complete":
                    ledger["status"] = status
                    return
            # one test evaluation per cell at its own largest point, after training
            for cell in protocol["queue"]:
                key = cell_key(cell)
                dest = out / key
                if claim_test_receipt(ledger, key) == "complete":
                    continue
                write_json(ledger_path, ledger)
                if clock() >= deadline - RESERVE_SECONDS:
                    ledger["status"] = "wallclock_stop"
                    return
                record = next(r for r in protocol["cache_records"] if r["dataset"] == cell["dataset"])
                pack = load_tensor(REPO / record["path"])
                x, y = pack["f_te"], pack["y_te"].long()
                del pack
                meta = record["metadata"]
                if tensor_sha(x) != meta["test_feat_sha"] or tensor_sha(y) != meta["test_label_sha"]:
                    raise RuntimeError("test identity mismatch for " + cell["dataset"])
                checkpoint = dest / ("budget_" + str(protocol["points"][-1]) + ".pt")
                state = load_tensor(checkpoint)
                core = RouteBCore.from_state_dict(state["core"])
                if core.J != protocol["points"][-1]:
                    raise RuntimeError("test endpoint mismatch for " + key)
                metrics, predictions = evaluate(x.to("cuda"), y.to("cuda"), core.W)
                save_tensor(dest / "test_predictions.pt",
                            {"predictions": predictions, "labels": y,
                             "test_row_ids": torch.arange(len(y))})
                write_json(dest / "test.json", {
                    "J": core.J, "protocol_sha256": ph, "metrics": metrics,
                    "checkpoint_sha256": sha(checkpoint),
                    "test_label_sha256": meta["test_label_sha"]})
                ledger["test_receipts"][key] = "complete"
                write_json(ledger_path, ledger)
                del x, y, state, core
            ledger["status"] = "complete"
        except Exception as exc:
            ledger["status"] = "failed"
            ledger["failure"] = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            ledger["elapsed_window_seconds"] = clock() - ledger["started_at_unix"]
            write_json(ledger_path, ledger)


def summarize(experiment: str):
    protocol = read_json(experiment_dir(experiment) / "protocol.json")
    out = experiment_dir(experiment)
    rows, missing = [], []
    for cell in protocol["queue"]:
        key = cell_key(cell)
        dest = out / key
        result_path, test_path = dest / "result.json", dest / "test.json"
        if not result_path.exists() or not test_path.exists():
            missing.append(key)
            continue
        result, test = read_json(result_path), read_json(test_path)
        raw = load_tensor(dest / "test_predictions.pt")
        pred, labels = raw["predictions"], raw["labels"]
        ok = (tensor_sha(pred) == test["metrics"]["prediction_sha256"]
              and test["metrics"]["correct"] == int((pred == labels).sum()))
        if not ok:
            raise RuntimeError("stored test prediction does not reproduce: " + key)
        rows.append({"cell": key, "method": cell["method"], "tau": cell["tau"],
                     "bound": cell["bound"], "dataset": cell["dataset"], "seed": cell["seed"],
                     "status": result["status"], "J": result["J"],
                     "test_accuracy": test["metrics"]["accuracy"],
                     "validation": [{"J": m["J"], "accuracy": m["validation"]["accuracy"],
                                     "samples_seen": m["samples_seen"], "epoch": m["epoch"]}
                                    for m in result["metrics"]],
                     "samples_seen": result["samples_seen"], "vote_calls": result["vote_calls"],
                     "weight_summary": result["weight_summary"],
                     "elapsed_seconds": result["elapsed_seconds"]})
    summary = {"experiment": experiment, "complete": not missing, "missing": missing,
               "cells": rows, "protocol_sha256": sha(out / "protocol.json"),
               "no_automatic_expansion": True}
    if experiment == "e1":
        summary["by_tau"] = {}
        for row in rows:
            summary["by_tau"].setdefault("%g" % row["tau"], []).append(row["test_accuracy"])
    write_json(out / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=tuple(EXPERIMENTS))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args(argv)
    if args.prepare:
        protocol = prepare(args.experiment)
        print(json.dumps({"experiment": args.experiment, "cells": len(protocol["queue"]),
                          "protocol_sha256": sha(experiment_dir(args.experiment) / "protocol.json"),
                          "training_started": False}, ensure_ascii=False))
    elif args.run:
        prepare(args.experiment)  # verify caches and freeze the protocol first
        protocol = read_json(experiment_dir(args.experiment) / "protocol.json")
        require_approval(protocol)
        run_experiment(args.experiment)
    else:
        print(json.dumps({k: v for k, v in summarize(args.experiment).items()
                          if k in ("experiment", "complete", "missing")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
