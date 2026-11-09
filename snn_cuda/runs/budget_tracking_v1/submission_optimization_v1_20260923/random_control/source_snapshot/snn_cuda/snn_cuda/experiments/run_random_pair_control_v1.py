"""Fixed RAND random-pairing control (P3 ablation). --prepare is read-only on data.

RAND keeps the frozen A semantics (batch-frozen W, best rival class, unit margin
gate, full-feature votes) and replaces only the coordinate selector with a
dedicated uniform random permutation per V != 0 class row.

--run requires a matching, separately recorded user approval for
10 training cells / 30 validation points / 10 test evaluations /
3600 wall-clock seconds. No downloads, no hyperparameter search, no best-epoch
selection, and no historical output overwrite.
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

from snn_cuda.tc_crp_core import centered_demand
from snn_cuda.random_pair_control_core import (METHOD, RandomPairCore, advance_to_next_point,
                                               pair_seed_for, tensor_sha)
from snn_cuda.experiments.run_publication_v22 import vote_batch as legacy_vote

REPO = Path(__file__).resolve().parents[3]
STAGE = "submission_optimization_v1_20260923"
OUT = REPO / "snn_cuda/runs/budget_tracking_v1" / STAGE / "random_control"
DOCS = REPO / "docs/budget_tracking_v1" / STAGE
EQUAL_J = REPO / "snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922"

DATASETS = ("mnist", "fmnist")
SEEDS = (101, 211, 307, 401, 503)
POINTS = (3187200, 6374400, 12748800)
MAX_TRAINING_CELLS = 10
MAX_VALIDATION_POINTS = 30
MAX_TEST_EVALUATIONS = 10
MAX_WALL_SECONDS = 3600
RESERVE_SECONDS = 30
FAMILY_SIZE = 2
PRACTICAL_DIFFERENCE = 0.005

SOURCES = (
    "snn_cuda/snn_cuda/tc_crp_core.py",
    "snn_cuda/snn_cuda/pairing.py",
    "snn_cuda/snn_cuda/random_pair_control_core.py",
    "snn_cuda/snn_cuda/experiments/run_publication_v22.py",
    "snn_cuda/snn_cuda/experiments/run_random_pair_control_v1.py",
    "snn_cuda/tests/test_random_pair_control.py",
    f"docs/budget_tracking_v1/{STAGE}/random_control_protocol_v1.md",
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
    return torch.load(path, map_location="cpu", weights_only=True)


def grid():
    """Seed-major order: for each seed, mnist then fmnist. RAND only."""
    return [(dataset, seed) for seed in SEEDS for dataset in DATASETS]


# ------------------------------------------------------------------- protocol

def prepare(out: Path = OUT, repo: Path = REPO):
    inventory = read_json(repo / "snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922"
                          / "preparation_inventory.json")
    for cache in inventory["caches"]:
        path = repo / cache["path"]
        if sha(path) != cache["sha256"]:
            raise RuntimeError("Frozen feature cache changed: " + cache["dataset"])
    equal_protocol = read_json(EQUAL_J / "protocol.json")
    reuse = read_json(repo / "snn_cuda/runs/budget_tracking_v1" / STAGE / "inventory"
                      / "reuse_manifest.json")
    reuse_cells = [{"dataset": cell["dataset"], "seed": cell["seed"],
                    "endpoint_path": cell["endpoint_path"],
                    "endpoint_sha256": cell["endpoint_sha256"],
                    "test_path": cell["test_path"],
                    "protocol_sha256": cell["protocol_sha256"]}
                   for cell in reuse["cells"]]
    protocol = {
        "schema": "tc-crp-random-control-v1",
        "approval_required": True,
        "methods": [METHOD],
        "reference_method": "A",
        "datasets": list(DATASETS), "seeds": list(SEEDS),
        "classes": 10, "dim": 784, "batch": 128, "k": 128, "bound": 10**9,
        "margin": 1, "epochs_max": 20, "points": list(POINTS),
        "train_pool": 59000, "validation_size": 5900, "training_size": 53100,
        "split": equal_protocol["split"],
        "order": equal_protocol["order"],
        "initialization": equal_protocol["initialization"],
        "pair_seed_rule": "1000003 + run_seed, dedicated CPU generator, algorithm torch.randperm",
        "pairing": ("per V != 0 class row in ascending class order, one uniform permutation rho; "
                    "(p_l, n_l) = (rho[l], rho[d-k+l]); +e_p - e_n; a pair whose endpoint is at "
                    "the bound is dropped with no replacement or resampling; prefix commits only"),
        "primary": "official test accuracy at J=12748800 compared with the frozen A endpoint",
        "validation": "three fixed J points, descriptive curves only; never select checkpoints",
        "test": "one fixed-final-J evaluation per cell, only after all 10 training cells reach B",
        "max_training_cells": MAX_TRAINING_CELLS,
        "max_validation_points": MAX_VALIDATION_POINTS,
        "max_test_evaluations": MAX_TEST_EVALUATIONS,
        "max_wall_seconds": MAX_WALL_SECONDS, "shutdown_reserve_seconds": RESERVE_SECONDS,
        "device": "single RTX 4050; CUDA float64 scores, frozen CPU integer update core",
        "run_order": [list(cell) for cell in grid()],
        "statistics": {
            "contrasts": ["A-RAND"],
            "family_size": FAMILY_SIZE, "family_alpha": 0.05,
            "n_required": len(SEEDS),
            "interval": ("paired Student t; descriptive 95% and Bonferroni simultaneous 97.5% "
                         "two-sided per test (t with 4 degrees of freedom at 0.9875)"),
            "practical_accuracy_difference": PRACTICAL_DIFFERENCE,
            "benefit": "simultaneous lower bound > 0 supports A over RAND on that task",
            "meaningful_benefit": "simultaneous lower bound > 0.005 additionally supports >= 0.5 pp",
            "missing": "no endpoint substitution, no extra seeds, no new test after seeing RAND",
        },
        "reuse": {"rule": "read the ten frozen A endpoints and their test predictions",
                  "cells": reuse_cells},
        "cache_records": inventory["caches"],
        "source_sha256": {p: sha(repo / p) for p in SOURCES},
    }
    path = out / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise RuntimeError("Protocol already frozen with different contents; do not silently replace it")
    if not path.exists():
        write_json(path, protocol)
        for relative in SOURCES:
            destination = out / "source_snapshot" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((repo / relative).read_bytes())
    return protocol


def require_approval(protocol, approval_path: Path = None, repo: Path = REPO,
                     protocol_path: Path = None):
    approval_path = Path(approval_path) if approval_path else OUT / "approval.json"
    protocol_path = Path(protocol_path) if protocol_path else OUT / "protocol.json"
    if not approval_path.exists():
        raise RuntimeError("No user-approved 10-cell / 3600-second budget recorded")
    approval = read_json(approval_path)
    expected = {"approved": True, "protocol_sha256": sha(protocol_path),
                "max_training_cells": MAX_TRAINING_CELLS,
                "max_wall_seconds": MAX_WALL_SECONDS,
                "max_validation_points": MAX_VALIDATION_POINTS,
                "max_test_evaluations": MAX_TEST_EVALUATIONS}
    if any(approval.get(k) != value for k, value in expected.items()) or not approval.get("user_instruction"):
        raise RuntimeError("Approval does not match this frozen protocol")
    for relative, digest in protocol["source_sha256"].items():
        if sha(repo / relative) != digest:
            raise RuntimeError("Source changed after protocol freeze: " + relative)
    return approval


def check_deadline(deadline, reserve_seconds: int = RESERVE_SECONDS, clock=time.time):
    """Close the window permanently once the recorded deadline minus reserve passes."""
    if clock() >= deadline - reserve_seconds:
        raise RuntimeError("Original wall-clock window is exhausted; no restart or extension")


def claim_test_receipt(ledger: dict, key: str) -> str:
    """Refuse to silently repeat a test whose outcome is unknown."""
    existing = ledger.setdefault("test_receipts", {}).get(key)
    if existing is None:
        ledger["test_receipts"][key] = "started"
        return "started"
    if existing != "complete":
        raise RuntimeError("Interrupted test call requires audit; do not silently repeat")
    return "complete"


@contextmanager
def stage_lock(path):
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


def host_gpu_gate(repo: Path = REPO):
    release = read_json(repo / "snn_cuda/runs/budget_tracking_v1/v24_release.json")
    if not release.get("completed") or not release.get("no_more_gpu_jobs"):
        raise RuntimeError("V2.4 executor release is absent")
    names = ("run_accuracy_efficiency", "run_p1p2.sh", "watch_cut_tet.sh",
             "run_random_pair_control_v1")
    if os.name == "nt":
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"],
            text=True, timeout=60)
        entries = json.loads(raw)
        if not isinstance(entries, list):
            entries = [entries]
        busy = [str(p["ProcessId"]) for p in entries
                if any(n in (p.get("CommandLine") or "") for n in names) and p["ProcessId"] != os.getpid()]
    else:
        raw = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True, timeout=60)
        busy = [line.split()[0] for line in raw.splitlines()
                if any(n in line for n in names) and str(os.getpid()) not in line.split()[0]]
    if busy:
        raise RuntimeError("Competing compute still present, PIDs: " + ",".join(busy))
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=60).strip()
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True, timeout=60).strip()
    rows = gpu.splitlines()
    if len(rows) != 1 or "4050" not in gpu or int(rows[0].rsplit(",", 1)[1]) > 1024 or apps:
        raise RuntimeError("Expected one idle RTX 4050; do not overlap another GPU job")
    return {"gpu": gpu, "v24_release_sha256": sha(repo / "snn_cuda/runs/budget_tracking_v1/v24_release.json"),
            "checked_at_unix": time.time(), "no_competing_compute_apps": True}


# ------------------------------------------------------------------- training

def load_split(protocol, dataset, seed, device):
    record = next(x for x in protocol["cache_records"] if x["dataset"] == dataset)
    pack = load_tensor(REPO / record["path"])
    x, y = pack["f_all"], pack["y_all"].long()
    del pack  # Test tensors never enter the training function.
    meta = record["metadata"]
    if (tensor_sha(x) != meta["feat_sha"] or tensor_sha(y) != meta["label_sha"]
            or tuple(x.shape) != (59000, 784) or x.dtype != torch.int32
            or int(x.min()) < 0 or int(x.max()) > 1024
            or int(y.min()) < 0 or int(y.max()) > 9):
        raise RuntimeError("Training feature/label identity or range mismatch")
    permutation = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    vi, ti = permutation[:5900], permutation[5900:]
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


def rand_vote_function(xb, yb, w_cpu):
    return legacy_vote(xb, yb, w_cpu.to(xb.device), margin=1)[0].cpu()


def one_run(x, y, xv, yv, identity, config, dest, protocol_hash, deadline,
            clock=time.time, vote_function=None):
    """Resumable RAND stream driver; tests pass small synthetic CPU arrays here."""
    dest = Path(dest)
    identity = dict(identity, method=METHOD)
    vote_function = vote_function or rand_vote_function
    candidates = [load_tensor(p) for p in [dest / "resume.pt", *sorted(dest.glob("budget_*.pt"))]
                  if p.exists()]
    for candidate in candidates:
        if (candidate["identity"] != identity or candidate["protocol_sha256"] != protocol_hash
                or candidate["config"] != config):
            raise RuntimeError("Checkpoint identity, source, or protocol mismatch")
    if candidates:
        state = max(candidates, key=lambda s: (s["core"]["J"], s["samples_seen"], len(s["metrics"])))
        state.pop("predictions", None)
        core = RandomPairCore.from_state_dict(state["core"])
        order_generator = torch.Generator().manual_seed(identity["seed"])
        order_generator.set_state(state["order_rng"])
    else:
        core = RandomPairCore(config["classes"], config["dim"], config["k"], config["bound"],
                              pair_seed=pair_seed_for(identity["seed"]))
        order_generator = torch.Generator().manual_seed(identity["seed"])
        state = dict(identity=identity, config=deepcopy(config), protocol_sha256=protocol_hash,
                     epoch=0, cursor=0, perm=None, samples_seen=0, order_hashes=[], metrics=[],
                     vote_calls=0, elapsed_seconds=0.0, core=core.state_dict(),
                     order_rng=order_generator.get_state())
    start = clock()
    prior_elapsed = state["elapsed_seconds"]
    run_config = dict(config)
    run_config["deadline"] = deadline
    run_config["reserve_seconds"] = config.get("reserve_seconds", RESERVE_SECONDS)

    def persist(path=None, predictions=None):
        core.check_invariants()
        state["core"] = core.state_dict()
        state["order_rng"] = order_generator.get_state()
        state["elapsed_seconds"] = prior_elapsed + max(0, clock() - start)
        payload = dict(state)
        if predictions is not None:
            payload["predictions"] = predictions
        save_tensor(path or dest / "resume.pt", payload)

    while True:
        status, state = advance_to_next_point(core, order_generator, x, y, run_config, state,
                                              vote_function, clock)
        if status != "checkpoint":
            persist()
            return status, state
        target = config["points"][len(state["metrics"])]
        if clock() >= deadline - run_config["reserve_seconds"]:
            persist()
            return "wallclock_stop", state
        metrics, predictions = evaluate(xv, yv, core.W)
        state["metrics"].append(dict(J=target, validation=metrics,
                                     samples_seen=state["samples_seen"],
                                     epoch=state["epoch"], weight_sha256=tensor_sha(core.W),
                                     partial_batch=core.pending is not None))
        persist(dest / ("budget_" + str(target) + ".pt"), predictions)
        persist()


# ----------------------------------------------------------------- statistics

def paired_statistics(values, family_size=FAMILY_SIZE):
    from scipy.stats import t
    n = len(values)
    if n != len(SEEDS):
        raise ValueError("The primary contrast requires all five paired seeds")
    mean = sum(values) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
    se = sd / math.sqrt(n)
    q95 = float(t.ppf(.975, n - 1))
    qsim = float(t.ppf(1 - .05 / (2 * family_size), n - 1))
    return {"n": n, "paired_differences": values, "mean": mean, "sample_sd": sd,
            "ci95": [mean - q95 * se, mean + q95 * se],
            "simultaneous_ci": [mean - qsim * se, mean + qsim * se],
            "zero_observed_seed_variance": sd == 0}


def summarize(protocol, out: Path = OUT):
    reference = {cell["dataset"]: {} for cell in protocol["reuse"]["cells"]}
    for cell in protocol["reuse"]["cells"]:
        test = read_json(REPO / cell["test_path"])
        reference[cell["dataset"]][cell["seed"]] = test["metrics"]["accuracy"]
    cells, missing = {}, []
    for dataset, seed in grid():
        dest = out / dataset / ("seed_" + str(seed))
        train, test = dest / "result.json", dest / "test.json"
        if not train.exists() or not test.exists():
            missing.append([dataset, seed])
            continue
        tr, te = read_json(train), read_json(test)
        raw = load_tensor(dest / "test_predictions.pt")
        pred, labels = raw["predictions"], raw["labels"]
        if (tr["status"] != "complete" or tr["J"] != POINTS[-1]
                or te["J"] != POINTS[-1]
                or tensor_sha(labels) != te["test_label_sha256"]
                or tensor_sha(pred) != te["metrics"]["prediction_sha256"]
                or te["metrics"]["n"] != len(labels)
                or te["metrics"]["correct"] != int((pred == labels).sum())
                or te["metrics"]["ties"] != int((pred == -1).sum())):
            raise RuntimeError("Saved RAND test predictions do not reproduce the reported accuracy")
        cells[(dataset, seed)] = te["metrics"]["accuracy"]
    result = {"complete": not missing, "missing": missing, "primary_contrasts": {},
              "protocol_sha256": sha(out / "protocol.json"), "no_automatic_expansion": True}
    if not missing:
        for dataset in DATASETS:
            differences = [100.0 * (reference[dataset][seed] - cells[(dataset, seed)])
                           for seed in SEEDS]
            stats = paired_statistics(differences)
            lo, hi = stats["simultaneous_ci"]
            stats["positive_lower_bound"] = lo > 0
            stats["lower_bound_above_0_5pp"] = lo > 100.0 * PRACTICAL_DIFFERENCE
            stats["interval_crosses_zero"] = lo <= 0 <= hi
            stats["rand_better"] = hi < 0
            result["primary_contrasts"][dataset + "/A-RAND"] = stats
    write_json(out / "summary.json", result)
    return result


# ---------------------------------------------------------------------- stage

def run_stage(protocol, out: Path = OUT, clock=time.time):
    require_approval(protocol, out / "approval.json", protocol_path=out / "protocol.json")
    with stage_lock(out / "stage.lock"):
        ledger_path = out / "ledger.json"
        ledger = read_json(ledger_path) if ledger_path.exists() else {
            "started_at_unix": clock(), "status": "running", "cells": {}, "test_receipts": {}}
        if ledger["status"] in ("complete", "failed", "not_reached", "wallclock_stop"):
            raise RuntimeError("Stage closed; no automatic restart or budget extension")
        deadline = ledger["started_at_unix"] + protocol["max_wall_seconds"]
        check_deadline(deadline, protocol["shutdown_reserve_seconds"], clock)
        write_json(ledger_path, ledger)
        try:
            gate = host_gpu_gate()
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            if not torch.cuda.is_available() or "4050" not in torch.cuda.get_device_name(0):
                raise RuntimeError("Approved CUDA device unavailable")
            gate["environment"] = {"torch": str(torch.__version__), "python": sys.version,
                                   "platform": platform.platform(), "cuda": torch.version.cuda}
            previous_gate = out / "preflight.json"
            if previous_gate.exists() and read_json(previous_gate)["environment"] != gate["environment"]:
                raise RuntimeError("Runtime changed during this control; do not mix environments")
            write_json(previous_gate, gate)
            ph = sha(out / "protocol.json")
            config = {key: protocol[key] for key in
                      ("classes", "dim", "k", "bound", "batch", "epochs_max", "points")}
            config["reserve_seconds"] = protocol["shutdown_reserve_seconds"]
            for dataset, seed in grid():
                key = dataset + "/seed_" + str(seed)
                dest = out / dataset / ("seed_" + str(seed))
                if ledger["cells"].get(key, {}).get("status") == "complete":
                    continue
                if clock() >= deadline - protocol["shutdown_reserve_seconds"]:
                    ledger["status"] = "wallclock_stop"
                    return
                ledger["cells"][key] = {"status": "running"}
                write_json(ledger_path, ledger)
                x, y, xv, yv, ti, vi, identity = load_split(protocol, dataset, seed, "cuda")
                save_tensor(dest / "split_ids.pt", {"train": ti, "validation": vi})
                status, state = one_run(x, y, xv, yv, identity, config, dest, ph, deadline, clock)
                torch.cuda.synchronize()
                write_json(dest / "result.json", {
                    "status": status, "method": METHOD, "dataset": dataset, "seed": seed,
                    "J": state["core"]["J"], "protocol_sha256": ph, "identity": identity,
                    "metrics": state["metrics"], "samples_seen": state["samples_seen"],
                    "order_hashes": state["order_hashes"], "vote_calls": state["vote_calls"],
                    "elapsed_seconds": state["elapsed_seconds"], "test_calls_in_training": 0,
                    "pair_rng_sha256": hashlib.sha256(
                        bytes(state["core"]["rng"].numpy().tobytes())).hexdigest(),
                    "integer_rowsum_bound_budget_checks_passed": True,
                    "memory_identity_checked": False})
                ledger["cells"][key] = {"status": status, "J": state["core"]["J"]}
                write_json(ledger_path, ledger)
                print(json.dumps({"cell": key, "status": status, "J": state["core"]["J"]}), flush=True)
                del x, y, xv, yv, state
                if status != "complete":
                    ledger["status"] = status
                    return
            for dataset, seed in grid():
                key = dataset + "/seed_" + str(seed)
                dest = out / dataset / ("seed_" + str(seed))
                if claim_test_receipt(ledger, key) == "complete":
                    continue
                write_json(ledger_path, ledger)
                if clock() >= deadline - protocol["shutdown_reserve_seconds"]:
                    ledger["status"] = "wallclock_stop"
                    return
                record = next(x for x in protocol["cache_records"] if x["dataset"] == dataset)
                pack = load_tensor(REPO / record["path"])
                x, y = pack["f_te"], pack["y_te"].long()
                del pack
                meta = record["metadata"]
                if (tensor_sha(x) != meta["test_feat_sha"] or tensor_sha(y) != meta["test_label_sha"]
                        or tuple(x.shape) != (10000, 784) or int(x.min()) < 0 or int(x.max()) > 1024):
                    raise RuntimeError("Test identity/shape/range mismatch")
                checkpoint = dest / ("budget_" + str(POINTS[-1]) + ".pt")
                state = load_tensor(checkpoint)
                core = RandomPairCore.from_state_dict(state["core"])
                if (core.J != POINTS[-1] or state["protocol_sha256"] != ph
                        or state["identity"]["dataset"] != dataset
                        or state["identity"]["seed"] != seed):
                    raise RuntimeError("Test endpoint mismatch")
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
            summarize(protocol)
            ledger["status"] = "complete"
        except Exception as exc:
            ledger["status"] = "failed"
            ledger["failure"] = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            ledger["elapsed_window_seconds"] = clock() - ledger["started_at_unix"]
            write_json(ledger_path, ledger)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args(argv)
    if args.prepare:
        protocol = prepare()
        print(json.dumps({"protocol": str(OUT / "protocol.json"), "sha256": sha(OUT / "protocol.json"),
                          "training_started": False}))
    elif args.run:
        protocol = read_json(OUT / "protocol.json")
        require_approval(protocol)
        prepare()  # Verify cache hashes and frozen sources before starting.
        run_stage(protocol)
    else:
        protocol = read_json(OUT / "protocol.json")
        print(json.dumps(summarize(protocol)))


if __name__ == "__main__":
    main()
