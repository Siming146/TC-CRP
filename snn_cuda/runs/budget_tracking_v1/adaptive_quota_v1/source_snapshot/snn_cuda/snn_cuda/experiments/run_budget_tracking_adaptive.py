"""Adaptive-quota probe (S-H2-ada): small-scope spend/budget check, approved 2026-09-20.

    python snn_cuda/experiments/run_budget_tracking_adaptive.py --preflight
    python snn_cuda/experiments/run_budget_tracking_adaptive.py --run

Scope: seed 17 on both datasets only; the comparison arm reuses confirmation_v1.
No downloads, no edits to incumbent modules, no test evaluation, no automatic
budget extension. This stage reports spend rate, batch count and budget reach;
it does NOT evaluate an accuracy gate.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "snn_cuda/runs/budget_tracking_v1"
OUT = BASE / "adaptive_quota_v1"
V24 = REPO / "snn_cuda/runs/publication_v24/compare_efficiency"
METHODS = ("S-H2-ada",)
DATASETS = ("mnist", "fmnist")
SEEDS = (17,)
CACHE = {
    "mnist": "mnist_n60000_2cdf8b19703dd4b8.pt",
    "fmnist": "fmnist_n60000_a4e295e95a7bb8af.pt",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()



def verify_pilot_inputs():
    """Keep original algorithm files, frozen reference, and caches unchanged."""
    old = read_json(BASE / "pilot/protocol.json")
    for name, digest in old["sources"].items():
        if sha(REPO / name) != digest or sha(BASE / "pilot/source_snapshot" / name) != digest:
            raise RuntimeError("Original algorithm/source changed: " + name)
    for dataset in DATASETS:
        path = REPO / old["cache_paths"][dataset]
        identity = read_json(path.with_suffix(".identity.json"))
        pilot_result = read_json(BASE / "pilot/H2" / dataset / "seed_2026/result.json")
        if identity != old["cache_metadata"][dataset] or sha(path) != pilot_result["identity"]["cache_file_sha"]:
            raise RuntimeError("Original data cache changed: " + dataset)
    old_ledger = read_json(BASE / "pilot/ledger.json")
    if len(old_ledger["attempts"]) != 12 or any(a["status"] != "complete" for a in old_ledger["attempts"]):
        raise RuntimeError("Original pilot is not fully complete")


def gates():
    """No torch import or GPU allocation before coordination checks pass."""
    verify_pilot_inputs()
    approval = read_json(OUT / "approval.json")
    if not (approval.get("approved") and approval["max_attempts"] == 2
            and approval["max_wall_seconds"] == 900
            and approval["seeds"] == list(SEEDS)
            and approval["methods"] == list(METHODS)
            and approval["datasets"] == list(DATASETS)):
        raise RuntimeError("Missing matching user approval")
    release_path = BASE / "v24_release.json"
    if not release_path.exists():
        raise RuntimeError("WAITING: V2.4 executor release record is absent")
    release = read_json(release_path)
    if not (release.get("completed") is True and release.get("no_more_gpu_jobs") is True
            and release.get("confirmed_by") and release.get("evidence")):
        raise RuntimeError("WAITING: incomplete V2.4 executor confirmation")
    for dataset in DATASETS:
        for method in ("A", "H2", "CUM", "float_linear_free",
                       "perceptron_multiclass", "tet", "ettfs"):
            path = V24 / "P2" / method / dataset / "budget_60/seed_2026.json"
            value = read_json(path)
            if value.get("method") != method or not value.get("history"):
                raise RuntimeError("V2.4 completion artifact missing/invalid: " + str(path))
    # Sandbox process namespaces cannot establish that host jobs are absent.
    init_name = Path("/proc/1/comm").read_text().strip()
    if "codex" in init_name or "sandbox" in init_name:
        raise RuntimeError("Host process inspection required; do not bypass the sandbox check")
    ps = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
    for line in ps.splitlines():
        if any(name in line for name in ("run_accuracy_efficiency", "run_p1p2.sh", "watch_cut_tet.sh")):
            raise RuntimeError("WAITING: external queue process still exists: " + line.strip())
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"
    ], text=True).strip()
    rows = gpu.splitlines()
    if len(rows) != 1 or "4050" not in rows[0]:
        raise RuntimeError("Expected the approved single RTX 4050")
    _, used, util = rows[0].rsplit(",", 2)
    apps = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader",
    ], text=True).strip()
    app_lines = [ln for ln in apps.splitlines() if ln.strip()]
    # Laptop/WSL idle still holds ~400 MiB and can show single-digit util with
    # no compute process. Occupied training used multiple GB. Fail only on a
    # real compute app or more than 1 GB resident.
    if app_lines or int(used) > 1024:
        raise RuntimeError("WAITING: GPU is not idle: " + gpu + " apps=" + apps)
    return {"approval_sha256": sha(OUT / "approval.json"),
            "release_sha256": sha(release_path), "gpu_query": gpu,
            "checked_at_unix": time.time()}


def freeze_protocol(gate_record):
    sources = sorted((REPO / "snn_cuda/snn_cuda").rglob("*.py"))
    sources += [REPO / "snn_cuda/tests/test_budget_tracking_pilot.py",
                REPO / "snn_cuda/tests/test_budget_tracking_adaptive.py",
                REPO / "snn_cuda/tests/test_budget_tracking_confirmation.py",
                REPO / "snn_cuda/tools/adaptive_quota_core.py"]
    manifest = {str(p.relative_to(REPO)): sha(p) for p in sources}
    proposal = {
        "version": "BT-adaptive-quota-probe-v1",
        "plan": "docs/budget_tracking_v1/adaptive_quota_v1/probe_protocol_20260920.md",
        "methods": list(METHODS), "datasets": list(DATASETS), "seeds": list(SEEDS),
        "batch": 128, "k": 128, "Q": 65536, "bound": 10**9, "margin": 1,
        "epochs_max": 10, "max_attempts": 2, "wall_seconds_max": 900,
        "budget": "B=2*128*10*ceil(N_train/128)*3; points=floor_even(B/4,B/2,B)",
        "split": "cached pool; 10% validation; randperm seed=run seed",
        "order": "CPU torch.Generator seeded by run seed; fresh randperm per epoch",
        "probe": "first 128 training-split rows, fixed before training",
        "cache_paths": {d: "snn_cuda/runs/publication_v22/features/" + CACHE[d] for d in DATASETS},
        "cache_metadata": {d: read_json(REPO / "snn_cuda/runs/publication_v22/features" /
                                        Path(CACHE[d]).with_suffix(".identity.json")) for d in DATASETS},
        "primary": "validation accuracy at B; ties wrong; no best-epoch selection",
        "test": "no evaluation; cached test tensors discarded at load, never passed to training",
        "execution": "CUDA float64 scores; CPU int32 W/int64 memory and reference stable pairing",
        "commit": "single complete pair; freeze votes once; ascending rows; save cursors",
        "gate": "none: probe reports spend rate, batches and budget reach only",
        "feedback_gate": "none: single-arm probe has no comparison arm in this stage",
        "run_order": [[m, d, s] for s in SEEDS for d in DATASETS for m in METHODS],
        "pilot_protocol_sha256": sha(BASE / "pilot/protocol.json"),
        "plan_sha256": sha(REPO / "gpt_plan.md"),
        "approval_sha256": sha(OUT / "approval.json"),
        "changes_from_pilot": "only the pair quota: leading top-k/bottom-k pairs with gap>Q; k, Q, memory, subtraction, data, B and epochs unchanged",
        "sources": manifest,
    }
    path = OUT / "protocol.json"
    if path.exists():
        frozen = read_json(path)
        if frozen != proposal:
            raise RuntimeError("Frozen protocol/source changed; no silent re-freeze")
    else:
        for relative in manifest:
            dest = OUT / "source_snapshot" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((REPO / relative).read_bytes())
        (OUT / "plan_snapshot.md").write_bytes((REPO / "gpt_plan.md").read_bytes())
        write_json(path, proposal)
    write_json(OUT / "preflight.json", gate_record)
    return sha(path)


def save_tensor(torch, path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def load_data(torch, dataset, seed):
    from snn_cuda.experiments.conserved_ttfs import sha256_of_tensor
    root = REPO / "snn_cuda/runs/publication_v22/features"
    path = root / CACHE[dataset]
    metadata = read_json(path.with_suffix(".identity.json"))
    pack = torch.load(path, map_location="cpu", weights_only=False)
    X, y = pack["f_all"], pack["y_all"].long()
    del pack  # Test tensors are never retained, transferred, or evaluated.
    if sha256_of_tensor(X) != metadata["feat_sha"] or sha256_of_tensor(y) != metadata["label_sha"]:
        raise RuntimeError("Feature/label hash mismatch")
    if X.shape != (59000, 784) or int(X.min()) < 0 or int(X.max()) > 1024:
        raise RuntimeError("Unexpected cached training pool/encoding range")
    if int(y.min()) < 0 or int(y.max()) > 9:
        raise RuntimeError("Invalid training labels")
    g = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(len(y), generator=g)
    vi, ti = permutation[:5900], permutation[5900:]
    identity = {"dataset": dataset, "seed": seed, "N_train": len(ti), "N_val": len(vi),
                "feature_sha": metadata["feat_sha"], "label_sha": metadata["label_sha"],
                "split_sha": sha256_of_tensor(permutation), "cache_file_sha": sha(path),
                "sample_id_kind": "immutable cache row index; not claimed original IDX index"}
    return X[ti].cuda(), y[ti].cuda(), X[vi].cuda(), y[vi].cuda(), ti, vi, identity


def evaluate(torch, state, X, y):
    W = state["engine"]["W"].cuda().double()
    with torch.no_grad():
        scores = X.double() @ W.t()
        best = scores.max(1).values
        unique = scores.eq(best[:, None]).sum(1).eq(1)
        pred = scores.argmax(1)
        pred[~unique] = -1
        sy = scores.gather(1, y[:, None]).flatten()
        other = scores.clone()
        other.scatter_(1, y[:, None], float("-inf"))
        margins = sy - other.max(1).values
        value = {"accuracy": float(pred.eq(y).double().mean()),
                 "hinge": float((1 - margins).clamp(min=0).mean()),
                 "mean_margin": float(margins.mean())}
    return value, pred.cpu()


def one_run(torch, method, dataset, seed, protocol_hash, deadline):
    from snn_cuda.budget_tracking_adaptive import begin_batch, commit, diagnostics, initial_state
    from snn_cuda.experiments.conserved_ttfs import sha256_of_tensor
    from snn_cuda.experiments.run_publication_v22 import vote_batch
    dest = OUT / method / dataset / ("seed_" + str(seed))
    checkpoint = dest / "resume.pt"
    t0 = time.time()
    X, y, Xv, yv, train_ids, val_ids, identity = load_data(torch, dataset, seed)
    load_seconds = time.time() - t0
    B = 2 * 128 * 10 * ((len(y) + 127) // 128) * 3
    points = [(B // divisor) // 2 * 2 for divisor in (4, 2, 1)]
    generator = torch.Generator().manual_seed(seed)
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["identity"] != identity or state["protocol_sha256"] != protocol_hash:
            raise RuntimeError("Checkpoint identity/protocol changed")
        generator.set_state(state["generator"])
    else:
        state = {"engine": initial_state(method), "identity": identity,
                 "protocol_sha256": protocol_hash, "B": B, "points": points,
                 "epoch": 0, "sample_cursor": 0, "perm": None,
                 "generator": generator.get_state(), "samples_seen": 0,
                 "order_hashes": [], "metrics": [], "val_calls": 0,
                 "probe_calls": 0, "test_calls": 0,
                 "timing": {"load": 0., "train": 0., "validation": 0., "probe": 0., "io": 0.}}
        save_tensor(torch, dest / "split_ids.pt", {"train": train_ids, "val": val_ids})
    state["timing"]["load"] += load_seconds
    engine = state["engine"]
    torch.cuda.reset_peak_memory_stats()

    def persist():
        tick = time.time()
        state["generator"] = generator.get_state()
        save_tensor(torch, checkpoint, state)
        state["timing"]["io"] += time.time() - tick

    while len(state["metrics"]) < len(points):
        # Reserve time to flush the small CPU checkpoint and ledger.
        if time.time() >= deadline - 15:
            persist()
            return "wallclock_stop"
        next_point = points[len(state["metrics"])]
        if engine["J"] > next_point:
            raise ArithmeticError("Missed exact budget checkpoint")
        if engine["J"] < next_point:
            tick = time.time()
            if engine["pending"] is None:
                if state["perm"] is None or state["sample_cursor"] >= len(y):
                    if state["epoch"] >= 10:
                        break
                    state["epoch"] += 1
                    state["perm"] = torch.randperm(len(y), generator=generator)
                    state["order_hashes"].append(sha256_of_tensor(state["perm"]))
                    state["sample_cursor"] = 0
                lo = state["sample_cursor"]
                idx = state["perm"][lo:lo + 128].cuda()
                V, _, _, _, _ = vote_batch(X[idx], y[idx], engine["W"].cuda(), 1)
                begin_batch(engine, V)
                state["sample_cursor"] += len(idx)
                state["samples_seen"] += len(idx)
            commit(engine, 1)
            state["timing"]["train"] += time.time() - tick
        if engine["J"] == next_point:
            # Do not consume another pair or recalculate this batch's votes.
            if time.time() >= deadline - 15:
                persist()
                return "wallclock_stop"
            tick = time.time()
            val, predictions = evaluate(torch, state, Xv, yv)
            state["val_calls"] += 1
            state["timing"]["validation"] += time.time() - tick
            tick = time.time()
            probe, _ = evaluate(torch, state, X[:128], y[:128])
            state["probe_calls"] += 1
            state["timing"]["probe"] += time.time() - tick
            record = {"budget": next_point, "val": val, "train_probe": probe,
                      "diagnostics": diagnostics(engine), "samples_seen": state["samples_seen"],
                      "epoch": state["epoch"], "pred_sha256": sha256_of_tensor(predictions)}
            state["metrics"].append(record)
            save_tensor(torch, dest / ("budget_" + str(next_point) + ".pt"),
                        {"state": state, "predictions": predictions, "val_cache_row_ids": val_ids})
            persist()
            print(json.dumps({"method": method, "dataset": dataset, "seed": seed,
                              "J": next_point, "B": B, "val": val["accuracy"]}), flush=True)
        elif engine["pending"] is None and engine["batches"] % 100 == 0:
            persist()
    status = "complete" if engine["J"] == B else "not_reached"
    persist()
    write_json(dest / "result.json", {
        "status": status, "method": method, "dataset": dataset, "seed": seed,
        "B": B, "J": engine["J"], "protocol_sha256": protocol_hash,
        "identity": identity, "metrics": state["metrics"], "timing_seconds": state["timing"],
        "order_hashes": state["order_hashes"], "samples_seen": state["samples_seen"],
        "diagnostics": diagnostics(engine), "val_calls": state["val_calls"],
        "probe_calls": state["probe_calls"], "test_calls": state["test_calls"],
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })
    return status


def sanity(torch, deadline):
    from snn_cuda.budget_tracking_adaptive import apply_S_adaptive
    from snn_cuda.budget_tracking_adaptive import begin_batch, commit, initial_state
    from snn_cuda.experiments.run_publication_v22 import vote_batch
    X, y, _, _, _, _, _ = load_data(torch, "mnist", 17)
    for method in METHODS:
        receipt = OUT / "sanity" / (method + ".json")
        if receipt.exists():
            if not read_json(receipt).get("passed"):
                raise RuntimeError("Previous sanity attempt failed; do not silently repeat")
            continue
        if time.time() >= deadline - 15:
            raise RuntimeError("No sanity time remains")
        write_json(receipt, {"started": True, "passed": False, "training_batches": 1})
        state = initial_state(method)
        V, _, _, _, _ = vote_batch(X[:128], y[:128], state["W"].cuda(), 1)
        V = V.cpu()
        W, memory = state["W"].clone(), state["memory"].clone()
        begin_batch(state, V)
        while state["pending"] is not None:
            commit(state, 1)
        apply_S_adaptive(method, W, memory, V, 128, 10**9)
        if not torch.equal(W, state["W"]) or not torch.equal(memory, state["memory"]):
            raise ArithmeticError("Sanity/reference mismatch")
        write_json(receipt, {"passed": True, "training_batches": 1, "J": state["J"]})


def summarize():
    """Probe summary: spend rate, batches and budget reach. No accuracy gate."""
    rows, missing, spend = [], [], []
    for dataset in DATASETS:
        for seed in SEEDS:
            for method in METHODS:
                path = OUT / method / dataset / ("seed_" + str(seed)) / "result.json"
                if not path.exists():
                    missing.append([method, dataset, seed])
                    continue
                result = read_json(path)
                rows.append(result)
                diag = result["diagnostics"]
                spend.append({
                    "id": "/".join((method, dataset, str(seed))),
                    "status": result["status"], "J": result["J"], "B": result["B"],
                    "batches": diag["batches"], "active_rows": diag["active_rows"],
                    "kept_pair_ratio": diag["kept_pair_ratio"],
                    "rows_full_quota_ratio": diag["rows_full_quota_ratio"],
                    "rows_kept_zero": diag["rows_kept_zero"],
                    "tracking_frobenius": diag["tracking_frobenius"],
                    "identity_max_error": diag["identity_max_error"],
                    "rowsum_max_abs": diag["rowsum_max_abs"],
                    "val_at_B": (result["metrics"][-1]["val"]["accuracy"]
                                 if result["metrics"] else None),
                })
    write_json(OUT / "summary.json", {
        "stage": "adaptive-quota probe: spend rate, batches, budget reach",
        "accuracy_gate_evaluated": False,
        "reason": "single-arm probe; the fixed-quota comparison arm is reused from confirmation_v1",
        "complete": not missing, "missing": missing, "spend": spend, "runs": rows,
        "main_method": "A", "no_automatic_expansion": True})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--first-only", action="store_true",
                        help="Run only S-H2-ada/mnist/17, then stop for inspection")
    args = parser.parse_args(argv)
    if args.first_only and not args.run:
        parser.error("--first-only requires --run")
    # Refuse duplicate execution before any CUDA allocation.
    OUT.mkdir(parents=True, exist_ok=True)
    stage_lock = (OUT / "stage.lock").open("a")
    fcntl.flock(stage_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gate_record = gates()
    if args.preflight:
        print(json.dumps(gate_record, indent=2))
        return 0
    (OUT).mkdir(parents=True, exist_ok=True)
    with (OUT / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger_path = OUT / "ledger.json"
        if ledger_path.exists():
            ledger = read_json(ledger_path)
            if ledger.get("status") == "finished_no_automatic_expansion":
                print("Already finished; no duplicate execution", flush=True)
                return 0
        else:
            ledger = {"started_at_unix": time.time(), "max_wall_seconds": 900, "attempts": []}
            write_json(ledger_path, ledger)
        deadline = ledger["started_at_unix"] + 900
        if time.time() >= deadline - 15:
            raise RuntimeError("Approved wall-clock window exhausted")
        import torch
        sys.path.insert(0, str(REPO / "snn_cuda"))
        torch.set_num_threads(1)
        if not torch.cuda.is_available() or "4050" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Approved CUDA device unavailable; no environment changes allowed")
        gate_record["environment"] = {"python": sys.version, "executable": sys.executable,
                                      "conda": os.environ.get("CONDA_PREFIX"),
                                      "torch": torch.__version__, "cuda": torch.version.cuda,
                                      "platform": platform.platform()}
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        check = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests",
                                "-p", "test_budget_tracking_*.py"],
                               cwd=str(REPO / "snn_cuda"), env=env, capture_output=True,
                               text=True, timeout=min(60, max(1, deadline - time.time() - 15)))
        write_json(OUT / "unit_checks.json", {"returncode": check.returncode,
                                                    "stdout": check.stdout, "stderr": check.stderr})
        if check.returncode:
            raise RuntimeError("Confirmation CPU unit checks failed")
        protocol_hash = freeze_protocol(gate_record)
        sanity(torch, deadline)
        # Prespecified order: seed, dataset, method.
        for seed in SEEDS:
            for dataset in DATASETS:
                for method in METHODS:
                    if args.first_only and (dataset, seed, method) != ("mnist", 17, "S-H2-ada"):
                        continue
                    run_id = "/".join((method, dataset, str(seed)))
                    entry = next((a for a in ledger["attempts"] if a["id"] == run_id), None)
                    if entry and entry["status"] in ("complete", "not_reached"):
                        continue
                    if time.time() >= deadline - 15:
                        return 2
                    if entry is None:
                        if len(ledger["attempts"]) >= 2:
                            raise RuntimeError("Attempt budget exhausted")
                        entry = {"id": run_id, "status": "running", "started": time.time()}
                        ledger["attempts"].append(entry)
                    elif not (OUT / method / dataset / ("seed_" + str(seed)) / "resume.pt").exists():
                        raise RuntimeError("Interrupted attempt lacks checkpoint; no free restart")
                    write_json(ledger_path, ledger)
                    try:
                        entry["status"] = one_run(torch, method, dataset, seed, protocol_hash, deadline)
                    except BaseException as exc:
                        entry["status"] = "failed"
                        entry["error"] = repr(exc)
                        raise
                    finally:
                        ledger["elapsed_seconds"] = time.time() - ledger["started_at_unix"]
                        write_json(ledger_path, ledger)
                        summarize()
                    if entry["status"] == "wallclock_stop":
                        return 2
        ledger["status"] = ("first_run_finished_inspection_required" if args.first_only
                            else "finished_no_automatic_expansion")
        write_json(ledger_path, ledger)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
