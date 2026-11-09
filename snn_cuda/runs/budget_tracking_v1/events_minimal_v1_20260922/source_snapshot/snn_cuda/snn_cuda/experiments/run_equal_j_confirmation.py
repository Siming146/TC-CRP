"""Fixed A/CUM/H2 equal-J confirmation. --prepare is read-only on data.

--run requires a matching, separately recorded user approval. No downloads,
hyperparameter search, best-epoch selection, or historical result overwrites.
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

from snn_cuda.tc_crp_core import TCCRPCore, centered_demand
from snn_cuda.experiments.run_publication_v22 import vote_batch as legacy_vote

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922"
METHODS = ("A", "CUM", "H2")
DATASETS = ("mnist", "fmnist")
SEEDS = (101, 211, 307, 401, 503)
POINTS = (3187200, 6374400, 12748800)
SOURCES = (
    "snn_cuda/snn_cuda/tc_crp_core.py",
    "snn_cuda/snn_cuda/pairing.py",
    "snn_cuda/snn_cuda/pairing2.py",
    "snn_cuda/snn_cuda/experiments/run_publication_v22.py",
    "snn_cuda/snn_cuda/experiments/run_equal_j_confirmation.py",
    "snn_cuda/tests/test_equal_j_confirmation.py",
    "docs/budget_tracking_v1/equal_j_protocol_v1_20260922.md",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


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
    # Rotate arm order by seed; keep each same-seed dataset triplet together.
    return [(method, dataset, seed)
            for i, seed in enumerate(SEEDS) for dataset in DATASETS
            for method in METHODS[i % 3:] + METHODS[:i % 3]]


def prepare():
    inventory = read_json(OUT / "preparation_inventory.json")
    for cache in inventory["caches"]:
        path = REPO / cache["path"]
        if sha(path) != cache["sha256"] or read_json(path.with_suffix(".identity.json")) != cache["metadata"]:
            raise RuntimeError("Frozen feature cache changed: " + cache["dataset"])
    protocol = {
        "schema": "tc-crp-equal-j-v1", "approval_required": True,
        "methods": list(METHODS), "datasets": list(DATASETS), "seeds": list(SEEDS),
        "classes": 10, "dim": 784, "batch": 128, "k": 128, "bound": 10**9,
        "margin": 1, "epochs_max": 20, "points": list(POINTS),
        "train_pool": 59000, "validation_size": 5900, "training_size": 53100,
        "split": "CPU randperm(pool), generator seeded by run seed; first 5900 validation",
        "order": "independent CPU generator with same run seed; fresh randperm each epoch",
        "initialization": "zero W and memory; no hidden layer; no centering",
        "primary": "official test accuracy at J=12748800; unique maximum required",
        "validation": "three fixed J points, descriptive curves only; never select checkpoints",
        "test": "one fixed-final-J evaluation per cell, only after all 30 training cells reach B",
        "max_training_cells": 30, "max_validation_points": 90, "max_test_evaluations": 30,
        "max_wall_seconds": 7200, "shutdown_reserve_seconds": 30,
        "device": "single RTX 4050; CUDA float64 scores, frozen CPU integer update core",
        "run_order": [list(cell) for cell in grid()],
        "statistics": {
            "contrasts": ["CUM-A", "H2-A", "H2-CUM"], "primary_budget": POINTS[-1],
            "n_required": 5, "family_size": 6, "family_alpha": 0.05,
            "interval": "paired Student t; descriptive 95% and Bonferroni simultaneous 99.1666667%",
            "practical_accuracy_difference": 0.005,
            "benefit": "simultaneous lower bound > 0",
            "exclude_meaningful_feedback_benefit": "H2-CUM simultaneous upper bound < 0.005",
            "equivalence": "only if whole simultaneous H2-CUM interval is inside [-0.005,+0.005]",
            "missing": "no endpoint substitution, no extra seeds, no primary inference on incomplete family",
        },
        "cache_records": inventory["caches"],
        "source_sha256": {p: sha(REPO / p) for p in SOURCES},
    }
    path = OUT / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise RuntimeError("Protocol already frozen with different contents; do not silently replace it")
    if not path.exists():
        write_json(path, protocol)
        for relative in SOURCES:
            dest = OUT / "source_snapshot" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((REPO / relative).read_bytes())
    return protocol


def require_approval(protocol):
    path = OUT / "approval.json"
    if not path.exists():
        raise RuntimeError("No user-approved 30-cell / 7200-second budget recorded")
    approval = read_json(path)
    expected = {"approved": True, "protocol_sha256": sha(OUT / "protocol.json"),
                "max_training_cells": 30, "max_wall_seconds": 7200, "max_test_evaluations": 30}
    if any(approval.get(k) != value for k, value in expected.items()) or not approval.get("user_instruction"):
        raise RuntimeError("Approval does not match this frozen protocol")
    for relative, digest in protocol["source_sha256"].items():
        if sha(REPO / relative) != digest:
            raise RuntimeError("Source changed after protocol freeze: " + relative)
    return approval


def host_gpu_gate():
    """Read current host state immediately before allocation, not old 'running' notes."""
    release = read_json(REPO / "snn_cuda/runs/budget_tracking_v1/v24_release.json")
    if not release.get("completed") or not release.get("no_more_gpu_jobs"):
        raise RuntimeError("V2.4 executor release is absent")
    names = ("run_accuracy_efficiency", "run_p1p2.sh", "watch_cut_tet.sh")
    if os.name == "nt":
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"],
            text=True, timeout=30)
        entries = json.loads(raw)
        if not isinstance(entries, list):
            entries = [entries]
        busy = [str(p["ProcessId"]) for p in entries
                if any(n in (p.get("CommandLine") or "") for n in names)]
    else:
        init = Path("/proc/1/comm").read_text().strip().lower()
        if "codex" in init or "sandbox" in init:
            raise RuntimeError("Host process inspection is required outside the sandbox PID namespace")
        raw = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True, timeout=30)
        busy = [line.split()[0] for line in raw.splitlines() if any(n in line for n in names)]
    if busy:
        raise RuntimeError("V2.4 queue still present, PIDs: " + ",".join(busy))
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=30).strip()
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True, timeout=30).strip()
    rows = gpu.splitlines()
    if len(rows) != 1 or "4050" not in gpu or int(rows[0].rsplit(",", 1)[1]) > 1024 or apps:
        raise RuntimeError("Expected one idle RTX 4050; do not overlap another GPU job")
    return {"gpu": gpu, "v24_release_sha256": sha(REPO / "snn_cuda/runs/budget_tracking_v1/v24_release.json"),
            "checked_at_unix": time.time(), "no_competing_compute_apps": True}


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


def one_run(method, x, y, xv, yv, identity, config, dest, protocol_hash, deadline, clock=time.time):
    """Resumable stream driver; tests pass small synthetic CPU arrays here."""
    dest = Path(dest)
    identity = dict(identity, method=method)
    candidates = [load_tensor(p) for p in [dest / "resume.pt", *sorted(dest.glob("budget_*.pt"))] if p.exists()]
    for candidate in candidates:
        if (candidate["identity"] != identity or candidate["protocol_sha256"] != protocol_hash
                or candidate["config"] != config):
            raise RuntimeError("Checkpoint identity, source, or protocol mismatch")
    generator = torch.Generator().manual_seed(identity["seed"])
    if candidates:
        state = max(candidates, key=lambda s: (s["core"]["J"], s["samples_seen"], len(s["metrics"])))
        state.pop("predictions", None)  # Predictions belong to the saved endpoint, not live state.
        core = TCCRPCore.from_state_dict(state["core"])
        generator.set_state(state["rng"])
    else:
        core = TCCRPCore(method, config["classes"], config["dim"], config["k"], config["bound"])
        state = dict(identity=identity, config=deepcopy(config), protocol_sha256=protocol_hash,
                     epoch=0, cursor=0, perm=None, samples_seen=0, order_hashes=[], metrics=[],
                     vote_calls=0, elapsed_seconds=0.0, core=core.state_dict(), rng=generator.get_state(),
                     audit_demand=None if method == "A" else torch.zeros_like(core.memory))
    start = clock()
    prior_elapsed = state["elapsed_seconds"]

    def persist(path=None, predictions=None):
        core.check_invariants()
        if method != "A":
            expected = state["audit_demand"] - core.W if method == "H2" else state["audit_demand"]
            if not torch.equal(core.memory, expected):
                raise ArithmeticError("Cumulative demand / actual-write memory identity failed")
        state["core"] = core.state_dict()
        state["rng"] = generator.get_state()
        state["elapsed_seconds"] = prior_elapsed + max(0, clock() - start)
        payload = dict(state)
        if predictions is not None:
            payload["predictions"] = predictions
        save_tensor(path or dest / "resume.pt", payload)

    while len(state["metrics"]) < len(config["points"]):
        if clock() >= deadline - config.get("reserve_seconds", 30):
            persist()
            return "wallclock_stop", state
        target = config["points"][len(state["metrics"])]
        if core.J > target:
            raise ArithmeticError("Missed exact J checkpoint")
        if core.J < target:
            if core.pending is None:
                if state["perm"] is None or state["cursor"] == len(y):
                    if state["epoch"] >= config["epochs_max"]:
                        persist()
                        return "not_reached", state
                    state["perm"] = torch.randperm(len(y), generator=generator)
                    state["order_hashes"].append(tensor_sha(state["perm"]))
                    state["epoch"] += 1
                    state["cursor"] = 0
                idx = state["perm"][state["cursor"]:state["cursor"] + config["batch"]].to(x.device)
                votes = legacy_vote(x[idx], y[idx], core.W.to(x.device), margin=1)[0].cpu()
                core.begin_batch(votes)
                if method != "A":
                    state["audit_demand"] += centered_demand(votes)
                state["vote_calls"] += 1
                state["cursor"] += len(idx)
                state["samples_seen"] += len(idx)
            core.advance(target)
        if core.J == target:
            if clock() >= deadline - config.get("reserve_seconds", 30):
                persist()
                return "wallclock_stop", state
            metrics, predictions = evaluate(xv, yv, core.W)
            state["metrics"].append(dict(J=target, validation=metrics, samples_seen=state["samples_seen"],
                                         epoch=state["epoch"], weight_sha256=tensor_sha(core.W),
                                         partial_batch=core.pending is not None))
            persist(dest / ("budget_" + str(target) + ".pt"), predictions)
            persist()
        elif core.pending is None and state["vote_calls"] % 100 == 0:
            persist()
    persist()
    return "complete", state


def paired_statistics(values, family_size=6):
    from scipy.stats import t
    n = len(values)
    if n != 5:
        raise ValueError("Primary contrasts require all five paired seeds")
    mean = sum(values) / n
    sd = math.sqrt(sum((x - mean)**2 for x in values) / (n - 1))
    se = sd / math.sqrt(n)
    q95, qsim = float(t.ppf(.975, n - 1)), float(t.ppf(1 - .05 / (2 * family_size), n - 1))
    return {"n": n, "paired_differences": values, "mean": mean, "sample_sd": sd,
            "ci95": [mean - q95 * se, mean + q95 * se],
            "simultaneous_ci": [mean - qsim * se, mean + qsim * se],
            "zero_observed_seed_variance": sd == 0}


def summarize(protocol):
    ph = sha(OUT / "protocol.json")
    cells, missing = {}, []
    for method, dataset, seed in grid():
        dest = OUT / method / dataset / ("seed_" + str(seed))
        train, test = dest / "result.json", dest / "test.json"
        if not train.exists() or not test.exists():
            missing.append([method, dataset, seed])
            continue
        tr, te = read_json(train), read_json(test)
        if (tr["status"] != "complete" or tr["J"] != POINTS[-1]
                or tr["protocol_sha256"] != ph or te["protocol_sha256"] != ph
                or te["J"] != POINTS[-1] or te["checkpoint_sha256"] != sha(dest / ("budget_" + str(POINTS[-1]) + ".pt"))):
            raise RuntimeError("Result/checkpoint identity mismatch")
        raw = load_tensor(dest / "test_predictions.pt")
        pred, labels = raw["predictions"], raw["labels"]
        if (pred.ndim != 1 or pred.shape != labels.shape or len(labels) == 0
                or tensor_sha(labels) != te["test_label_sha256"]
                or tensor_sha(pred) != te["metrics"]["prediction_sha256"]
                or te["metrics"]["n"] != len(labels)
                or te["metrics"]["correct"] != int((pred == labels).sum())
                or te["metrics"]["ties"] != int((pred == -1).sum())
                or not math.isclose(te["metrics"]["accuracy"], float((pred == labels).double().mean()),
                                    rel_tol=0, abs_tol=1e-12)):
            raise RuntimeError("Saved test predictions do not reproduce the reported accuracy")
        cells[(dataset, seed, method)] = (tr, te)
    result = {"complete": not missing, "missing": missing, "primary_contrasts": {},
              "protocol_sha256": ph, "no_automatic_expansion": True}
    if not missing:
        for dataset in DATASETS:
            for seed in SEEDS:
                splits = {cells[(dataset, seed, m)][0]["identity"]["split_sha256"] for m in METHODS}
                labels = {cells[(dataset, seed, m)][1]["test_label_sha256"] for m in METHODS}
                if len(splits) != 1 or len(labels) != 1:
                    raise RuntimeError("Paired arms do not share split/test identities")
            for better, reference in (("CUM", "A"), ("H2", "A"), ("H2", "CUM")):
                delta = [cells[(dataset, s, better)][1]["metrics"]["accuracy"] -
                         cells[(dataset, s, reference)][1]["metrics"]["accuracy"] for s in SEEDS]
                stats = paired_statistics(delta)
                lo, hi = stats["simultaneous_ci"]
                stats["positive_lower_bound"] = lo > 0
                if reference == "CUM":
                    stats["excludes_gain_at_least_0_5pp"] = hi < .005
                    stats["equivalent_within_0_5pp"] = lo > -.005 and hi < .005
                result["primary_contrasts"][dataset + "/" + better + "-" + reference] = stats
    write_json(OUT / "summary.json", result)
    return result


def run_stage(protocol):
    require_approval(protocol)  # Must precede all host/GPU queries and dataset loads.
    with stage_lock(OUT / "stage.lock"):
        ledger_path = OUT / "ledger.json"
        ledger = read_json(ledger_path) if ledger_path.exists() else {
            "started_at_unix": time.time(), "status": "running", "cells": {}, "test_receipts": {}}
        if ledger["status"] in ("complete", "failed", "not_reached", "wallclock_stop"):
            raise RuntimeError("Stage closed; no automatic restart or budget extension")
        deadline = ledger["started_at_unix"] + protocol["max_wall_seconds"]
        if time.time() >= deadline - 30:
            raise RuntimeError("Original wall-clock window is exhausted")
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
            previous_gate = OUT / "preflight.json"
            if previous_gate.exists() and read_json(previous_gate)["environment"] != gate["environment"]:
                raise RuntimeError("Runtime changed during this confirmation; do not mix environments")
            write_json(OUT / "preflight.json", gate)
            ph = sha(OUT / "protocol.json")
            config = {key: protocol[key] for key in ("classes", "dim", "k", "bound", "batch", "epochs_max", "points")}
            config["reserve_seconds"] = 30
            for method, dataset, seed in grid():
                key = method + "/" + dataset + "/seed_" + str(seed)
                dest = OUT / key
                if ledger["cells"].get(key, {}).get("status") == "complete":
                    continue
                if time.time() >= deadline - 30:
                    ledger["status"] = "wallclock_stop"
                    return
                # One initialization per cell; a interrupted process resumes its saved stream.
                ledger["cells"][key] = {"status": "running"}
                write_json(ledger_path, ledger)
                x, y, xv, yv, ti, vi, identity = load_split(protocol, dataset, seed, "cuda")
                save_tensor(dest / "split_ids.pt", {"train": ti, "validation": vi})
                status, state = one_run(method, x, y, xv, yv, identity, config, dest, ph, deadline)
                torch.cuda.synchronize()
                write_json(dest / "result.json", {
                    "status": status, "method": method, "dataset": dataset, "seed": seed,
                    "J": state["core"]["J"], "protocol_sha256": ph, "identity": identity,
                    "metrics": state["metrics"], "samples_seen": state["samples_seen"],
                    "order_hashes": state["order_hashes"], "vote_calls": state["vote_calls"],
                    "elapsed_seconds": state["elapsed_seconds"], "test_calls_in_training": 0,
                    "integer_rowsum_bound_budget_checks_passed": True,
                    "memory_identity_checked": method != "A"})
                ledger["cells"][key] = {"status": status, "J": state["core"]["J"]}
                write_json(ledger_path, ledger)
                print(json.dumps({"cell": key, "status": status, "J": state["core"]["J"]}), flush=True)
                del x, y, xv, yv, state
                if status != "complete":
                    ledger["status"] = status
                    return
            # Test all fixed final checkpoints only after training is complete.
            for method, dataset, seed in grid():
                key = method + "/" + dataset + "/seed_" + str(seed)
                dest = OUT / key
                if key in ledger["test_receipts"]:
                    if ledger["test_receipts"][key] != "complete":
                        raise RuntimeError("Interrupted test call requires audit; do not silently repeat")
                    continue
                if time.time() >= deadline - 30:
                    ledger["status"] = "wallclock_stop"
                    return
                ledger["test_receipts"][key] = "started"
                write_json(ledger_path, ledger)
                record = next(x for x in protocol["cache_records"] if x["dataset"] == dataset)
                pack = load_tensor(REPO / record["path"])
                x, y = pack["f_te"], pack["y_te"].long()
                del pack
                meta = record["metadata"]
                if (tensor_sha(x) != meta["test_feat_sha"] or tensor_sha(y) != meta["test_label_sha"]
                        or tuple(x.shape) != (10000, 784) or int(x.min()) < 0 or int(x.max()) > 1024):
                    raise RuntimeError("Test identity/shape/range mismatch")
                cp = dest / ("budget_" + str(POINTS[-1]) + ".pt")
                state = load_tensor(cp)
                core = TCCRPCore.from_state_dict(state["core"])
                if (core.J != POINTS[-1] or state["protocol_sha256"] != ph
                        or state["identity"]["method"] != method
                        or state["identity"]["dataset"] != dataset
                        or state["identity"]["seed"] != seed):
                    raise RuntimeError("Test endpoint mismatch")
                metrics, predictions = evaluate(x.to("cuda"), y.to("cuda"), core.W)
                save_tensor(dest / "test_predictions.pt", {"predictions": predictions, "labels": y,
                                                          "test_row_ids": torch.arange(len(y))})
                write_json(dest / "test.json", {"J": core.J, "protocol_sha256": ph, "metrics": metrics,
                                              "checkpoint_sha256": sha(cp),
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
            ledger["elapsed_window_seconds"] = time.time() - ledger["started_at_unix"]
            write_json(ledger_path, ledger)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args(argv)
    if args.prepare:
        prepare()
        print(json.dumps({"protocol": str(OUT / "protocol.json"), "sha256": sha(OUT / "protocol.json"),
                          "training_started": False}))
    else:
        protocol = read_json(OUT / "protocol.json")
        if args.run:
            require_approval(protocol)
            prepare()  # Verify cache hashes and frozen sources before starting.
            run_stage(protocol)
        else:
            print(json.dumps(summarize(protocol)))


if __name__ == "__main__":
    main()
