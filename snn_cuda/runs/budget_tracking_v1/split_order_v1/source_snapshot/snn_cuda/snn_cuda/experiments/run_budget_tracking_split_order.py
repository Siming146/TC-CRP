"""Fashion-MNIST split_seed × order_seed diagnosis. Independent 2026-09-19 approval.

    python snn_cuda/experiments/run_budget_tracking_split_order.py --audit
    python snn_cuda/experiments/run_budget_tracking_split_order.py --preflight
    python snn_cuda/experiments/run_budget_tracking_split_order.py --run

Does not retrain diagonal cells, edit shared algorithm files, evaluate the test
set, or reuse leftover wall-clock from earlier stages.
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
OUT = BASE / "split_order_v1"
V24 = REPO / "snn_cuda/runs/publication_v24/compare_efficiency"
METHODS = ("H2", "S-CUM", "S-H2")
DATASET = "fmnist"
SPLIT_SEEDS = (2026, 17)
ORDER_SEEDS = (2026, 17)
NEW_CELLS = ((2026, 17), (17, 2026))
REUSE_CELLS = ((2026, 2026), (17, 17))
REUSE_PATHS = {
    (2026, 2026): BASE / "pilot/{method}/fmnist/seed_2026",
    (17, 17): BASE / "confirmation_v1/{method}/fmnist/seed_17",
}
CACHE = "fmnist_n60000_a4e295e95a7bb8af.pt"
POINTS = (796800, 1593600, 3187200)
PANEL_N = 574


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


def tensor_sha(tensor):
    pkg = str(REPO / "snn_cuda")
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    from snn_cuda.experiments.conserved_ttfs import sha256_of_tensor
    return sha256_of_tensor(tensor)


def split_pool(torch, n_pool, split_seed):
    generator = torch.Generator().manual_seed(int(split_seed))
    permutation = torch.randperm(n_pool, generator=generator)
    return permutation[:5900], permutation[5900:], permutation


def epoch_perms(torch, n_train, order_seed, n_epochs):
    generator = torch.Generator().manual_seed(int(order_seed))
    return [torch.randperm(n_train, generator=generator) for _ in range(n_epochs)]


def cell_id(method, split_seed, order_seed):
    return "/".join((method, DATASET, "split_" + str(split_seed), "order_" + str(order_seed)))


def dest_dir(method, split_seed, order_seed):
    return OUT / method / DATASET / ("split_" + str(split_seed)) / ("order_" + str(order_seed))


def reuse_source(method, split_seed, order_seed):
    return Path(str(REUSE_PATHS[(split_seed, order_seed)]).format(method=method))


def audit_one(torch, method, split_seed, order_seed):
    source = reuse_source(method, split_seed, order_seed)
    result = read_json(source / "result.json")
    needed = ["result.json", "resume.pt", "split_ids.pt"] + ["budget_" + str(p) + ".pt" for p in POINTS]
    missing = [name for name in needed if not (source / name).exists()]
    ids = torch.load(source / "split_ids.pt", map_location="cpu", weights_only=False)
    val_ids, train_ids, full = split_pool(torch, 59000, split_seed)
    n_epochs = len(result["order_hashes"])
    perms = epoch_perms(torch, 53100, order_seed, n_epochs)
    order_ok = [tensor_sha(p) for p in perms] == result["order_hashes"]
    split_ok = bool(torch.equal(val_ids, ids["val"]) and torch.equal(train_ids, ids["train"]))
    diag = result["diagnostics"]
    ok = (not missing and result["status"] == "complete" and result["J"] == result["B"] == POINTS[-1]
          and len(result["metrics"]) == 3 and result["test_calls"] == 0
          and diag["identity_max_error"] == 0 and diag["rowsum_max_abs"] == 0
          and split_ok and order_ok
          and result["identity"]["split_sha"] == tensor_sha(full))
    return {
        "method": method, "split_seed": split_seed, "order_seed": order_seed,
        "source": str(source.relative_to(REPO)), "source_stage": source.parts[-4],
        "protocol_sha256": result.get("protocol_sha256"),
        "cache_file_sha": result["identity"]["cache_file_sha"],
        "split_sha": result["identity"]["split_sha"],
        "order_hashes": result["order_hashes"],
        "sequence_hashes": [tensor_sha(train_ids[p]) for p in perms],
        "train_base_sha": tensor_sha(train_ids),
        "passed": ok, "missing_files": missing, "split_ok": split_ok, "order_ok": order_ok,
        "J": result["J"], "B": result["B"], "status": result["status"],
        "identity_max_error": diag["identity_max_error"], "test_calls": result["test_calls"],
        "val_acc_B": result["metrics"][-1]["val"]["accuracy"],
    }


def build_panel(torch):
    a = torch.load(reuse_source("H2", 2026, 2026) / "split_ids.pt", map_location="cpu", weights_only=False)
    b = torch.load(reuse_source("H2", 17, 17) / "split_ids.pt", map_location="cpu", weights_only=False)
    panel = torch.tensor(sorted(set(a["val"].tolist()) & set(b["val"].tolist())), dtype=torch.long)
    train_hit = (sum(int(i) in set(a["train"].tolist()) for i in panel.tolist())
                 + sum(int(i) in set(b["train"].tolist()) for i in panel.tolist()))
    if len(panel) != PANEL_N or train_hit:
        raise RuntimeError("Common panel mismatch: n=%s train_hit=%s" % (len(panel), train_hit))
    return panel, tensor_sha(panel)


def audit_reuse():
    import torch
    torch.set_num_threads(1)
    rows = [audit_one(torch, m, s, o) for s, o in REUSE_CELLS for m in METHODS]
    panel, panel_sha = build_panel(torch)
    save_tensor(torch, OUT / "common_panel.pt", {"cache_row_ids": panel, "sha256": panel_sha})
    manifest = {
        "passed": all(r["passed"] for r in rows), "n_reused": len(rows),
        "panel_n": int(panel.numel()), "panel_sha256": panel_sha,
        "cells": rows, "note": "read-only references; not relabeled as new training",
    }
    write_json(OUT / "reuse_manifest.json", manifest)
    if not manifest["passed"]:
        raise RuntimeError("Reuse audit failed; not retraining diagonal cells")
    return manifest


def save_tensor(torch, path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def gates():
    approval = read_json(OUT / "approval.json")
    if not (approval.get("approved") and approval["max_attempts"] == 6
            and approval["max_wall_seconds"] == 3600
            and approval["datasets"] == [DATASET]
            and approval["new_cells"] == [list(c) for c in NEW_CELLS]):
        raise RuntimeError("Missing matching user approval")
    manifest = read_json(OUT / "reuse_manifest.json")
    if not manifest.get("passed") or manifest.get("n_reused") != 6:
        raise RuntimeError("Reuse manifest missing or failed")
    release = read_json(BASE / "v24_release.json")
    if not (release.get("completed") is True and release.get("no_more_gpu_jobs") is True):
        raise RuntimeError("WAITING: incomplete V2.4 executor confirmation")
    for method in ("A", "H2", "CUM", "float_linear_free", "perceptron_multiclass", "tet", "ettfs"):
        path = V24 / "P2" / method / DATASET / "budget_60/seed_2026.json"
        if not path.exists() or not read_json(path).get("history"):
            raise RuntimeError("V2.4 completion artifact missing: " + str(path))
    if "codex" in Path("/proc/1/comm").read_text() or "sandbox" in Path("/proc/1/comm").read_text():
        raise RuntimeError("Host process inspection required; do not bypass the sandbox check")
    ps = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
    blocked = ("run_accuracy_efficiency", "run_p1p2.sh", "run_budget_tracking_pilot.py",
               "run_budget_tracking_confirmation.py")
    for line in ps.splitlines():
        if any(name in line for name in blocked) and "run_budget_tracking_split_order.py" not in line:
            raise RuntimeError("WAITING: other GPU training still exists: " + line.strip())
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"
    ], text=True).strip()
    rows = gpu.splitlines()
    if len(rows) != 1 or "4050" not in rows[0]:
        raise RuntimeError("Expected the approved single RTX 4050")
    _, used, _util = rows[0].rsplit(",", 2)
    apps = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"
    ], text=True).strip()
    if [ln for ln in apps.splitlines() if ln.strip()] or int(used) > 1024:
        raise RuntimeError("WAITING: GPU is not idle: " + gpu + " apps=" + apps)
    return {"approval_sha256": sha(OUT / "approval.json"),
            "reuse_sha256": sha(OUT / "reuse_manifest.json"),
            "gpu_query": gpu, "checked_at_unix": time.time()}


def freeze_protocol(gate_record):
    sources = sorted((REPO / "snn_cuda/snn_cuda").rglob("*.py"))
    sources += [REPO / "snn_cuda/tests/test_budget_tracking_pilot.py",
                REPO / "snn_cuda/tests/test_budget_tracking_split_order.py"]
    manifest = {str(p.relative_to(REPO)): sha(p) for p in sources}
    proposal = {
        "version": "BT-split-order-v1", "plan": "gpt_plan.md V2.5 section 11",
        "methods": list(METHODS), "dataset": DATASET,
        "split_seeds": list(SPLIT_SEEDS), "order_seeds": list(ORDER_SEEDS),
        "new_cells": [list(c) for c in NEW_CELLS], "reuse_cells": [list(c) for c in REUSE_CELLS],
        "batch": 128, "k": 128, "Q": 65536, "bound": 10 ** 9, "margin": 1,
        "epochs_max": 10, "max_attempts": 6, "wall_seconds_max": 3600,
        "budget": "B=3187200; points=796800,1593600,3187200",
        "split": "randperm 59000 with split_seed; first 5900 val, remaining train list kept unsorted",
        "order": "independent Generator(order_seed); position randperm of the train list each epoch",
        "panel": "V_2026 ∩ V_17 sorted cache row ids; recorded n=574; never trained",
        "cache_path": "snn_cuda/runs/publication_v22/features/" + CACHE,
        "primary": "B-point accuracy on full 5900 and on the frozen common panel",
        "test": "no evaluation; cached test tensors discarded at load",
        "execution": "CUDA float64 scores; CPU int32 W/int64 memory and reference pairing",
        "changes_from_pilot": "split_seed and order_seed are independent; no algorithm change",
        "approval_sha256": sha(OUT / "approval.json"),
        "reuse_sha256": sha(OUT / "reuse_manifest.json"),
        "plan_sha256": sha(REPO / "gpt_plan.md"),
        "sources": manifest,
    }
    path = OUT / "protocol.json"
    if path.exists():
        if read_json(path) != proposal:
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


def load_data(torch, split_seed):
    from snn_cuda.experiments.conserved_ttfs import sha256_of_tensor
    path = REPO / "snn_cuda/runs/publication_v22/features" / CACHE
    metadata = read_json(path.with_suffix(".identity.json"))
    pack = torch.load(path, map_location="cpu", weights_only=False)
    X, y = pack["f_all"], pack["y_all"].long()
    del pack
    if sha256_of_tensor(X) != metadata["feat_sha"] or sha256_of_tensor(y) != metadata["label_sha"]:
        raise RuntimeError("Feature/label hash mismatch")
    val_ids, train_ids, full = split_pool(torch, len(y), split_seed)
    identity = {"dataset": DATASET, "split_seed": int(split_seed),
                "N_train": int(train_ids.numel()), "N_val": int(val_ids.numel()),
                "feature_sha": metadata["feat_sha"], "label_sha": metadata["label_sha"],
                "split_sha": sha256_of_tensor(full), "train_base_sha": sha256_of_tensor(train_ids),
                "cache_file_sha": sha(path),
                "sample_id_kind": "immutable cache row index; not claimed original IDX index"}
    return X[train_ids].cuda(), y[train_ids].cuda(), X[val_ids].cuda(), y[val_ids].cuda(), train_ids, val_ids, identity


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


def one_run(torch, method, split_seed, order_seed, protocol_hash, deadline):
    from snn_cuda.budget_tracking_pilot import begin_batch, commit, diagnostics, initial_state
    from snn_cuda.experiments.conserved_ttfs import sha256_of_tensor
    from snn_cuda.experiments.run_publication_v22 import vote_batch
    dest = dest_dir(method, split_seed, order_seed)
    checkpoint = dest / "resume.pt"
    t0 = time.time()
    X, y, Xv, yv, train_ids, val_ids, identity = load_data(torch, split_seed)
    identity["order_seed"] = int(order_seed)
    load_seconds = time.time() - t0
    B = 2 * 128 * 10 * ((len(y) + 127) // 128) * 3
    points = [(B // divisor) // 2 * 2 for divisor in (4, 2, 1)]
    generator = torch.Generator().manual_seed(int(order_seed))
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
                 "order_hashes": [], "sequence_hashes": [], "metrics": [],
                 "val_calls": 0, "probe_calls": 0, "test_calls": 0,
                 "timing": {"load": 0., "train": 0., "validation": 0., "probe": 0., "io": 0.}}
        save_tensor(torch, dest / "split_ids.pt", {"train": train_ids, "val": val_ids,
                                                   "split_seed": int(split_seed),
                                                   "order_seed": int(order_seed)})
    state["timing"]["load"] += load_seconds
    engine = state["engine"]
    torch.cuda.reset_peak_memory_stats()

    def persist():
        tick = time.time()
        state["generator"] = generator.get_state()
        save_tensor(torch, checkpoint, state)
        state["timing"]["io"] += time.time() - tick

    while len(state["metrics"]) < len(points):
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
                    state["sequence_hashes"].append(sha256_of_tensor(train_ids[state["perm"].cpu()]))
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
            print(json.dumps({"method": method, "dataset": DATASET,
                              "split_seed": split_seed, "order_seed": order_seed,
                              "J": next_point, "B": B, "val": val["accuracy"]}), flush=True)
        elif engine["pending"] is None and engine["batches"] % 100 == 0:
            persist()
    status = "complete" if engine["J"] == B else "not_reached"
    persist()
    write_json(dest / "result.json", {
        "status": status, "method": method, "dataset": DATASET,
        "split_seed": int(split_seed), "order_seed": int(order_seed),
        "B": B, "J": engine["J"], "protocol_sha256": protocol_hash,
        "identity": identity, "metrics": state["metrics"], "timing_seconds": state["timing"],
        "order_hashes": state["order_hashes"], "sequence_hashes": state["sequence_hashes"],
        "samples_seen": state["samples_seen"], "diagnostics": diagnostics(engine),
        "val_calls": state["val_calls"], "probe_calls": state["probe_calls"],
        "test_calls": state["test_calls"],
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "origin": "new_training",
    })
    return status


def sanity(torch, deadline):
    from snn_cuda.budget_tracking import apply_S
    from snn_cuda.budget_tracking_pilot import begin_batch, commit, initial_state
    from snn_cuda.experiments.run_publication_v22 import apply_H2, vote_batch
    X, y, _, _, _, _, _ = load_data(torch, 2026)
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
        if method == "H2":
            apply_H2(W, memory, V, 128, 10 ** 9)
        else:
            apply_S(method, W, memory, V, 128, 10 ** 9)
        if not torch.equal(W, state["W"]) or not torch.equal(memory, state["memory"]):
            raise ArithmeticError("Sanity/reference mismatch")
        write_json(receipt, {"passed": True, "training_batches": 1, "J": state["J"]})


def load_result(method, split_seed, order_seed):
    if (split_seed, order_seed) in REUSE_CELLS:
        path = reuse_source(method, split_seed, order_seed) / "result.json"
        value = read_json(path)
        value["origin"] = "reused"
        value["split_seed"] = split_seed
        value["order_seed"] = order_seed
        return value
    path = dest_dir(method, split_seed, order_seed) / "result.json"
    if not path.exists():
        return None
    return read_json(path)


def summarize():
    rows, missing, table = [], [], {}
    for split_seed, order_seed in ((2026, 2026), (2026, 17), (17, 2026), (17, 17)):
        key = "%s/%s" % (split_seed, order_seed)
        table[key] = {}
        for method in METHODS:
            result = load_result(method, split_seed, order_seed)
            if result is None or result.get("status") != "complete" or result.get("J") != POINTS[-1]:
                missing.append(cell_id(method, split_seed, order_seed))
                continue
            rows.append({"method": method, "split_seed": split_seed, "order_seed": order_seed,
                         "origin": result.get("origin"), "val": result["metrics"][-1]["val"]["accuracy"],
                         "J": result["J"]})
            table[key][method] = result["metrics"][-1]["val"]["accuracy"]
    deltas = {}
    for key, scores in table.items():
        if len(scores) == 3:
            deltas[key] = {"S-H2_minus_H2": scores["S-H2"] - scores["H2"],
                           "S-H2_minus_S-CUM": scores["S-H2"] - scores["S-CUM"]}
    write_json(OUT / "summary.json", {
        "complete": not missing, "missing": missing, "full_val_B": table, "deltas_B": deltas,
        "runs": rows, "main_method": "A", "no_automatic_expansion": True,
        "note": "full 5900-val B-point only; common-panel numbers are written in analysis",
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.audit:
        manifest = audit_reuse()
        print(json.dumps({"passed": manifest["passed"], "n_reused": manifest["n_reused"],
                          "panel_n": manifest["panel_n"]}, indent=2))
        return 0
    gate_record = gates()
    if args.preflight:
        print(json.dumps(gate_record, indent=2))
        return 0
    with (OUT / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger_path = OUT / "ledger.json"
        if ledger_path.exists():
            ledger = read_json(ledger_path)
            if ledger.get("status") == "finished_no_automatic_expansion":
                print("Already finished; no duplicate execution", flush=True)
                return 0
        else:
            ledger = {"started_at_unix": time.time(), "max_wall_seconds": 3600, "attempts": []}
            write_json(ledger_path, ledger)
        deadline = ledger["started_at_unix"] + 3600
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
        stdout, stderr, code = "", "", 0
        remain = deadline - time.time() - 15
        for pattern in ("test_budget_tracking_split_order.py", "test_budget_tracking_pilot.py"):
            check = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", pattern],
                cwd=str(REPO / "snn_cuda"), env=env, capture_output=True, text=True,
                timeout=min(90, max(1, remain)))
            stdout += check.stdout
            stderr += check.stderr
            code = code or check.returncode
            remain = deadline - time.time() - 15
        write_json(OUT / "unit_checks.json", {"returncode": code, "stdout": stdout, "stderr": stderr})
        if code:
            raise RuntimeError("Split-order CPU unit checks failed")
        protocol_hash = freeze_protocol(gate_record)
        sanity(torch, deadline)
        for split_seed, order_seed in NEW_CELLS:
            for method in METHODS:
                run_id = cell_id(method, split_seed, order_seed)
                entry = next((a for a in ledger["attempts"] if a["id"] == run_id), None)
                if entry and entry["status"] in ("complete", "not_reached"):
                    continue
                if time.time() >= deadline - 15:
                    return 2
                dest = dest_dir(method, split_seed, order_seed)
                if entry is None:
                    if len(ledger["attempts"]) >= 6:
                        raise RuntimeError("Attempt budget exhausted")
                    entry = {"id": run_id, "status": "running", "started": time.time()}
                    ledger["attempts"].append(entry)
                elif not (dest / "resume.pt").exists():
                    raise RuntimeError("Interrupted attempt lacks checkpoint; no free restart")
                write_json(ledger_path, ledger)
                try:
                    entry["status"] = one_run(torch, method, split_seed, order_seed,
                                              protocol_hash, deadline)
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
        ledger["status"] = "finished_no_automatic_expansion"
        write_json(ledger_path, ledger)
        summarize()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
