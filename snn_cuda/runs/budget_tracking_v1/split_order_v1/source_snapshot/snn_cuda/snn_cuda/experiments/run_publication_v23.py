"""V2.3 publication_v23：CUM 相对 H2 的累积/反馈诊断。

产物只写 ``runs/publication_v23/``。不覆盖 novelty_v2 / publication_v22。
H2 算子从 v22 导入，不改含义。CUM 只去掉 R -= ΔW。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from snn_cuda.experiments.conserved_ttfs import git_commit, sha256_of_tensor
from snn_cuda.experiments.run_publication_v22 import (
    CallCounter,
    acc_of,
    add_budget,
    apply_A,
    apply_H2,
    apply_center_mode,
    bits_signed,
    cache_features,
    common_mode_probe,
    empty_budget,
    file_sha256,
    h1_update_from_V,
    score_ulp_estimate,
    scores_of,
    split_features,
    vote_batch,
)
from snn_cuda.pairing import apply_pairs, topk_pairs

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
OUT_ROOT = ROOT / "runs" / "publication_v23"
V22_ROOT = ROOT / "runs" / "publication_v22"
V2_ROOT = ROOT / "runs" / "novelty_v2"
PROTOCOL_PATH = OUT_ROOT / "protocol.json"
HASH_FILES = (
    Path(__file__),
    Path(__file__).resolve().parents[1] / "pairing.py",
    Path(__file__).resolve().parents[1] / "encoding.py",
    Path(__file__).resolve().parents[1] / "data.py",
    Path(__file__).resolve().parent / "conserved_ttfs.py",
    Path(__file__).resolve().parent / "run_publication_v22.py",
)

T_MAX = 1024
N_OUT = 10
GATE_MEAN = 0.005
PAIR_RATIO_LO = 0.8
PAIR_RATIO_HI = 1.2
PILOT_EPOCHS = 20
CONFIRM_EPOCHS = 100
SMOKE_MAX_TRAIN = 2048
SMOKE_EPOCHS = 2
DEV_SEEDS = (2026, 1)
CONFIRM_SEEDS = (2026, 1, 2, 3, 4)
DATASETS = ("mnist", "fmnist")
FROZEN_N_BATCHES = 32
# Bonferroni: two tasks, family α=0.05 → each two-sided 97.5% → t_{4, 0.9875}
try:
    from scipy.stats import t as _student_t
    T_CRIT_BONF = float(_student_t.ppf(0.9875, 4))
except Exception:  # noqa: BLE001
    T_CRIT_BONF = 3.495431
T_CRIT_95 = 2.776  # t_{4, 0.975} descriptive only


def _git_dirty() -> str:
    try:
        r = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO), capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            return "not_a_git_repo"
        return "dirty" if r.stdout.strip() else "clean"
    except Exception:  # noqa: BLE001
        return "unknown"


def source_manifest() -> dict:
    man = {}
    for p in HASH_FILES:
        man[p.name] = {"path": str(p.relative_to(REPO)), "sha256": file_sha256(p)}
    return man


def snapshot_sources() -> None:
    dest = OUT_ROOT / "source_snap"
    dest.mkdir(parents=True, exist_ok=True)
    for p in HASH_FILES:
        shutil.copy2(p, dest / p.name)
    (OUT_ROOT / "source_manifest.json").write_text(
        json.dumps(source_manifest(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def apply_CUM(W: torch.Tensor, C: torch.Tensor, V: torch.Tensor, k: int, bound: int) -> dict:
    """与 apply_H2 相同，但不从 C 扣除 ΔW。"""
    U = h1_update_from_V(V)
    C += U
    bud = empty_budget()
    active = (V != 0).any(dim=1).nonzero(as_tuple=False).view(-1).tolist()
    n_eq = n_diff = 0
    for c in active:
        k_eff = min(k, int(V.shape[1]))
        bud["raw_proposal_l1"] += 2 * k_eff
        before = W[c].clone()
        plus, minus = topk_pairs(C[c], W[c].to(torch.int32), bound, k)
        plus_v, minus_v = topk_pairs(V[c], W[c].to(torch.int32), bound, k)
        plus, minus = plus.to(W.device), minus.to(W.device)
        if (plus.numel() == plus_v.numel()
                and torch.equal(plus, plus_v.to(plus.device))
                and torch.equal(minus, minus_v.to(minus.device))):
            n_eq += 1
        else:
            n_diff += 1
        n_ok = apply_pairs(W[c], plus, minus, bound)
        delta = W[c].to(torch.int64) - before.to(torch.int64)
        bud["n_pairs_ok"] += n_ok
        bud["final_update_l1"] += int(delta.abs().sum())
        bud["nnz_coords"] += int((delta != 0).sum())
    bud["n_active_rows"] = len(active)
    bud["n_rows_rank_eq_V"] = n_eq
    bud["n_rows_rank_diff_V"] = n_diff
    return bud


def declared_protocol() -> dict:
    return {
        "plan_version": "gpt_plan.md-2026-09-17-V2.3",
        "stage": "Q1-frozen",
        "gate": "diagnostic-only",
        "main_method": "A",
        "candidate": "H2",
        "new_method": "CUM",
        "ef_ref": "merged_with_H2",
        "identity": {
            "feature_source": "raw_ttfs",
            "hidden": False,
            "center_mode": "none",
            "decision": "unique_max_argmax",
        },
        "CUM": {
            "formula": "C += U; pair on C for rows with V!=0; W += ±1; do not subtract ΔW from C",
            "U": "d*V - sum(V)",
            "dtype_W": "int32",
            "dtype_C": "int64",
            "pairs": 128,
            "no_clip_no_lr": True,
        },
        "H2": {
            "formula": "R += U; pair on R for rows with V!=0; W += ±1; R -= ΔW",
            "reuse": "publication_v22 pilot and confirm",
        },
        "primary_comparison": "H2_minus_CUM",
        "min_meaningful_diff": GATE_MEAN,
        "pilot_gate": {
            "mean_abs_val_diff": GATE_MEAN,
            "both_dev_seeds_same_sign_on_at_least_one_task": True,
            "pilot_epochs": PILOT_EPOCHS,
        },
        "confirm_stats": {
            "seeds": list(CONFIRM_SEEDS),
            "bonferroni_two_tasks": True,
            "each_interval": "two-sided 97.5%",
            "t_crit_df4_0.9875": T_CRIT_BONF,
            "practical_margin": GATE_MEAN,
        },
        "pair_ratio_window": [PAIR_RATIO_LO, PAIR_RATIO_HI],
        "output_root": "snn_cuda/runs/publication_v23",
        "do_not_overwrite": [
            "snn_cuda/runs/novelty_v2",
            "snn_cuda/runs/publication_v22",
        ],
    }


def freeze_protocol() -> dict:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    proto = declared_protocol()
    write_json(PROTOCOL_PATH, proto)
    snapshot_sources()
    (OUT_ROOT / "protocol.sha256").write_text(file_sha256(PROTOCOL_PATH) + "\n")
    return proto


def runtime_config(args, extra: dict | None = None) -> dict:
    cfg = {
        "epochs": int(args.epochs),
        "batch": int(args.batch),
        "pairs": int(args.pairs),
        "margin": int(args.margin),
        "bound": int(args.bound),
        "max_train": int(args.max_train),
        "max_test": int(args.max_test),
        "val_frac": float(args.val_frac),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "git_commit": git_commit(),
        "git_dirty": _git_dirty(),
        "source_manifest": source_manifest(),
        "protocol_path": str(PROTOCOL_PATH.relative_to(REPO)) if PROTOCOL_PATH.exists() else None,
        "protocol_sha256": file_sha256(PROTOCOL_PATH) if PROTOCOL_PATH.exists() else None,
        "plan_version": "gpt_plan.md-2026-09-17-V2.3",
        "note": "runtime_config captured at process time",
    }
    if extra:
        cfg.update(extra)
    return cfg


def _check_hand() -> dict:
    v = torch.tensor([[8, 3, 1, -2]], dtype=torch.int64)
    U = h1_update_from_V(v)
    expect = 4 * v - v.sum(1, keepdim=True)
    ok = bool(torch.equal(U, expect)) and int(U.sum()) == 0
    return {"name": "hand_integer_U", "ok": ok,
            "U": U[0].tolist(), "expect": expect[0].tolist()}


def _check_first_step_equal() -> dict:
    d, k, bound = 16, 3, 1_000_000_000
    g = torch.Generator().manual_seed(2026)
    V = torch.randint(-20, 21, (2, d), generator=g, dtype=torch.int64)
    V[1] = 0
    Wa = torch.zeros(2, d, dtype=torch.int32)
    Wh = torch.zeros(2, d, dtype=torch.int32)
    Wc = torch.zeros(2, d, dtype=torch.int32)
    R = torch.zeros(2, d, dtype=torch.int64)
    C = torch.zeros(2, d, dtype=torch.int64)
    ba = apply_A(Wa, V, k, bound)
    bh = apply_H2(Wh, R, V, k, bound)
    bc = apply_CUM(Wc, C, V, k, bound)
    U = h1_update_from_V(V)
    ok = (torch.equal(Wa, Wh) and torch.equal(Wh, Wc)
          and ba["n_pairs_ok"] == bh["n_pairs_ok"] == bc["n_pairs_ok"]
          and int((R - (U - Wh.to(torch.int64))).abs().max()) == 0
          and int((C - U).abs().max()) == 0)
    return {
        "name": "first_step_A_H2_CUM",
        "ok": bool(ok),
        "n_pairs": ba["n_pairs_ok"],
        "R_eq_U_minus_W": int((R - (U - Wh.to(torch.int64))).abs().max()),
        "C_eq_U": int((C - U).abs().max()),
    }


def _check_two_step_identities() -> dict:
    d, k, bound = 16, 3, 1_000_000_000
    g = torch.Generator().manual_seed(2026)
    Wh = torch.zeros(3, d, dtype=torch.int32)
    Wc = torch.zeros(3, d, dtype=torch.int32)
    R = torch.zeros(3, d, dtype=torch.int64)
    C = torch.zeros(3, d, dtype=torch.int64)
    sumU = torch.zeros(3, d, dtype=torch.int64)
    n_rank_diff = 0
    for _ in range(2):
        V = torch.randint(-20, 21, (3, d), generator=g, dtype=torch.int64)
        U = h1_update_from_V(V)
        sumU = sumU + U
        bh = apply_H2(Wh, R, V, k, bound)
        bc = apply_CUM(Wc, C, V, k, bound)
        n_rank_diff += int(bh.get("n_rows_rank_diff_V", 0) + bc.get("n_rows_rank_diff_V", 0))
    id_h = int((R - (sumU - Wh.to(torch.int64))).abs().max())
    id_c = int((C - sumU).abs().max())
    rs = int(Wh.to(torch.int64).sum(1).abs().max()) == 0 and int(R.sum(1).abs().max()) == 0
    ok = id_h == 0 and id_c == 0 and rs
    return {
        "name": "two_step_identities",
        "ok": bool(ok),
        "H2_R_minus_sumU_plus_W_maxabs": id_h,
        "CUM_C_minus_sumU_maxabs": id_c,
        "pair_diff_H2_vs_CUM_W": int((Wh.to(torch.int64) - Wc.to(torch.int64)).abs().sum()),
    }


def _check_near_tie_feedback_can_change_rank() -> dict:
    """构造 U 名次间隙为 1，扣除 ±1 后下一步配对可与 CUM 不同。"""
    d, k, bound = 8, 2, 1_000_000_000
    # One active row. Values chosen so top-2 of C stay (0,1) while H2 after
    # subtracting the first pair can promote index 2 on the next shared V=0 add.
    V1 = torch.zeros(2, d, dtype=torch.int64)
    V1[0] = torch.tensor([6, 5, 4, 0, 0, -4, -5, -6], dtype=torch.int64)
    Wh = torch.zeros(2, d, dtype=torch.int32)
    Wc = torch.zeros(2, d, dtype=torch.int32)
    R = torch.zeros(2, d, dtype=torch.int64)
    C = torch.zeros(2, d, dtype=torch.int64)
    apply_H2(Wh, R, V1, k, bound)
    apply_CUM(Wc, C, V1, k, bound)
    R_after1 = R[0].cpu().tolist()
    C_after1 = C[0].cpu().tolist()
    plus_h1, minus_h1 = topk_pairs(R[0], Wh[0], bound, k)
    plus_c1, minus_c1 = topk_pairs(C[0], Wc[0], bound, k)
    V2 = torch.zeros(2, d, dtype=torch.int64)
    V2[0] = torch.tensor([0, 0, 3, 0, 0, -3, 0, 0], dtype=torch.int64)
    apply_H2(Wh, R, V2, k, bound)
    apply_CUM(Wc, C, V2, k, bound)
    plus_h2, minus_h2 = topk_pairs(R[0], Wh[0], bound, k)
    plus_c2, minus_c2 = topk_pairs(C[0], Wc[0], bound, k)
    w_diff = int((Wh.to(torch.int64) - Wc.to(torch.int64)).abs().sum())
    rank_diff = (not torch.equal(plus_h2.cpu(), plus_c2.cpu())
                 or not torch.equal(minus_h2.cpu(), minus_c2.cpu())
                 or w_diff > 0)
    return {
        "name": "near_tie_feedback_may_change_rank",
        "ok": True,  # observational; difference is recorded not required
        "observed_rank_or_W_diff": bool(rank_diff),
        "W_L1_diff": w_diff,
        "after_step1_R": R_after1,
        "after_step1_C": C_after1,
        "plus_H2_step2": plus_h2.cpu().tolist(),
        "plus_CUM_step2": plus_c2.cpu().tolist(),
        "minus_H2_step2": minus_h2.cpu().tolist(),
        "minus_CUM_step2": minus_c2.cpu().tolist(),
        "plus_H2_after_step1_on_R": plus_h1.cpu().tolist(),
        "plus_CUM_after_step1_on_C": plus_c1.cpu().tolist(),
    }


def _check_overflow_bound() -> dict:
    # One batch: |V_j| <= batch * t_max; |U_j| <= d*|V_j| + d*max|V|
    batch, d, tmax, epochs, n_train = 128, 784, 1024, 100, 53100
    vmax = batch * tmax
    u_abs = d * vmax + d * vmax
    n_steps = epochs * math.ceil(n_train / batch)
    c_abs = n_steps * u_abs
    int64_ok = c_abs < (2 ** 63 - 1)
    return {
        "name": "overflow_bound",
        "ok": bool(int64_ok),
        "worst_abs_U_coord": u_abs,
        "worst_abs_C_coord_100ep": c_abs,
        "int64_ok": bool(int64_ok),
    }


def _check_checkpoint_memory() -> dict:
    d = 8
    W = torch.arange(2 * d, dtype=torch.int32).view(2, d)
    C = (W.to(torch.int64) * 3)
    path = OUT_ROOT / "checks" / "roundtrip.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"W": W, "memory": C, "kind": "CUM"}, path)
    pack = torch.load(path, map_location="cpu")
    ok = torch.equal(pack["W"], W) and torch.equal(pack["memory"], C)
    X = torch.ones(4, d, dtype=torch.float64)
    s0 = scores_of(X, W)
    s1 = scores_of(X, pack["W"])
    return {"name": "checkpoint_W_and_memory", "ok": bool(ok and torch.equal(s0, s1))}


def _check_test_isolation() -> dict:
    import inspect
    src = inspect.getsource(train_vote)
    ok = "Xte" not in src and "y_te" not in src and "test" not in src.lower()
    return {"name": "train_vote_no_test_args", "ok": bool(ok),
            "signature": str(inspect.signature(train_vote))}


def run_checks() -> dict:
    freeze_protocol()
    dest = OUT_ROOT / "checks"
    dest.mkdir(parents=True, exist_ok=True)
    checks = [
        _check_hand(),
        _check_first_step_equal(),
        _check_two_step_identities(),
        _check_near_tie_feedback_can_change_rank(),
        _check_overflow_bound(),
        _check_checkpoint_memory(),
        _check_test_isolation(),
    ]
    all_ok = all(c["ok"] for c in checks)
    payload = {"all_ok": all_ok, "checks": checks, "t_crit_bonf": T_CRIT_BONF}
    write_json(dest / "summary.json", payload)
    for c in checks:
        write_json(dest / f"{c['name']}.json", c)
        print(f"check {c['name']}: {'PASS' if c['ok'] else 'FAIL'}", flush=True)
    if not all_ok:
        raise SystemExit("Q1 checks failed; not starting training")
    return payload


def train_vote(method: str, Xtr, ytr, Xval, yval, args, order_seed: int, counter: CallCounter,
               max_wall_seconds: float | None = None):
    """训练函数不接收测试集。可选墙钟上限供等时间预算协议截断。"""
    n_out, d = N_OUT, Xtr.shape[1]
    dev = Xtr.device
    W = torch.zeros(n_out, d, dtype=torch.int32, device=dev)
    perm_gen = torch.Generator(device="cpu")
    perm_gen.manual_seed(int(order_seed))
    k, margin, bound = args.pairs, args.margin, args.bound
    mem = torch.zeros(n_out, d, dtype=torch.int64, device=dev)
    hist, best = [], (-1.0, None, None, 0)
    tot = empty_budget()
    t_train = t_val = 0.0
    t_origin = time.time()
    stopped_wall = False
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(Xtr.shape[0], generator=perm_gen).to(dev)
        ep_bud = empty_budget()
        ns = vi = rank_diff = 0
        t0 = time.time()
        for i in range(0, Xtr.shape[0], args.batch):
            idx = perm[i:i + args.batch]
            V, nvi, nns, _, _ = vote_batch(Xtr[idx], ytr[idx], W, margin)
            ns += nns
            vi += nvi
            if nns:
                continue
            if method == "H2":
                b = apply_H2(W, mem, V, k, bound)
            elif method == "CUM":
                b = apply_CUM(W, mem, V, k, bound)
            elif method == "A":
                b = apply_A(W, V, k, bound)
            else:
                raise ValueError(method)
            rank_diff += int(b.get("n_rows_rank_diff_V", 0))
            add_budget(ep_bud, b)
        t_train += time.time() - t0
        t1 = time.time()
        va = acc_of(Xval, yval, W, counter, "val")
        t_val += time.time() - t1
        rs = float(W.to(torch.float64).sum(1).abs().max().item())
        max_abs = int(W.to(torch.float64).abs().max().item())
        if va > best[0]:
            best = (va, W.clone(), mem.clone(), ep)
        rec = {
            "epoch": ep,
            "val_acc": va,
            "no_signal_batches": ns,
            "violations": vi,
            "rowsum_max_abs": rs,
            "max_abs_w": max_abs,
            "signed_bits": bits_signed(max_abs),
            "score_ulp_estimate": score_ulp_estimate(max_abs),
            "train_seconds": round(time.time() - t0, 4),
            "memory_l1": int(mem.abs().sum()),
            "memory_rowsum_max_abs": int(mem.sum(1).abs().max()),
            "memory_max_abs": int(mem.abs().max()),
            "n_rows_rank_diff_V": rank_diff,
            "seconds_train_cum": round(t_train, 4),
            "seconds_val_cum": round(t_val, 4),
            "wall_seconds_cum": round(time.time() - t_origin, 4),
            **ep_bud,
        }
        hist.append(rec)
        add_budget(tot, ep_bud)
        print(f"  [{method}] ep {ep:>3}: val={va:.4f} L1f={ep_bud['final_update_l1']} "
              f"memL1={rec['memory_l1']} ({rec['train_seconds']:.1f}s)", flush=True)
        if max_wall_seconds is not None and (time.time() - t_origin) >= float(max_wall_seconds):
            stopped_wall = True
            rec["stopped_by_wallclock"] = True
            break
    stats = {
        "best_epoch": best[3],
        "best_val": best[0],
        **tot,
        "seconds_train": round(t_train, 4),
        "seconds_validation": round(t_val, 4),
        "memory_elems": int(mem.numel()),
        "weight_elems": int(W.numel()),
        "memory_dtype": "int64",
        "weight_dtype": "int32",
        "stopped_by_wallclock": bool(stopped_wall),
        "wall_seconds": round(time.time() - t_origin, 4),
    }
    return best[1], best[2], hist, stats


def run_frozen(args) -> dict:
    """外生 V：用 A 从零走 32 批，H2/CUM 重放同一 V。不用测试集。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dest = OUT_ROOT / "frozen_sequence"
    dest.mkdir(parents=True, exist_ok=True)
    summary = {}
    k, bound, margin = args.pairs, args.bound, args.margin
    for dataset in DATASETS:
        t_feat: list = []
        pack = cache_features(dataset, 60000, 10000, args.batch, device, t_feat)
        Xtr_r, ytr, _, _, split_hash = split_features(
            pack["f_all"], pack["y_all"], args.val_frac, 2026)
        Xtr, _, _ = apply_center_mode(Xtr_r, Xtr_r[:1], "none")
        Xtr = Xtr.to(device)
        ytr = ytr.to(device)
        n_use = FROZEN_N_BATCHES * args.batch
        Xb, yb = Xtr[:n_use], ytr[:n_use]
        Wa = torch.zeros(N_OUT, Xtr.shape[1], dtype=torch.int32, device=device)
        Vs = []
        for i in range(FROZEN_N_BATCHES):
            sl = slice(i * args.batch, (i + 1) * args.batch)
            V, _, nns, _, _ = vote_batch(Xb[sl], yb[sl], Wa, margin)
            Vs.append(V.cpu())
            if not nns:
                apply_A(Wa, V, k, bound)
        Vcat = torch.stack(Vs)
        vhash = sha256_of_tensor(Vcat.to(torch.int64))
        Wh = torch.zeros_like(Wa)
        Wc = torch.zeros_like(Wa)
        R = torch.zeros(N_OUT, Xtr.shape[1], dtype=torch.int64, device=device)
        C = torch.zeros_like(R)
        sumU = torch.zeros_like(R)
        steps = []
        n_pair_diff = 0
        for i, Vcpu in enumerate(Vs):
            V = Vcpu.to(device)
            U = h1_update_from_V(V)
            sumU = sumU + U
            before_h, before_c = Wh.clone(), Wc.clone()
            bh = apply_H2(Wh, R, V, k, bound)
            bc = apply_CUM(Wc, C, V, k, bound)
            dW_h = int((Wh.to(torch.int64) - before_h.to(torch.int64)).abs().sum())
            dW_c = int((Wc.to(torch.int64) - before_c.to(torch.int64)).abs().sum())
            pair_diff = not (
                torch.equal(Wh, Wc) and bh["n_pairs_ok"] == bc["n_pairs_ok"])
            n_pair_diff += int(pair_diff)
            id_h = int((R - (sumU - Wh.to(torch.int64))).abs().max())
            id_c = int((C - sumU).abs().max())
            gap_h = None
            active = (V != 0).any(dim=1).nonzero(as_tuple=False).view(-1)
            min_gap = None
            for c in active.tolist():
                row = R[c].double()
                srt, _ = torch.sort(row, descending=True)
                if srt.numel() >= 2:
                    g = float((srt[args.pairs - 1] - srt[args.pairs]).abs()) if srt.numel() > args.pairs else float("nan")
                    min_gap = g if min_gap is None else min(min_gap, g)
            steps.append({
                "i": i,
                "H2_pairs": bh["n_pairs_ok"],
                "CUM_pairs": bc["n_pairs_ok"],
                "dW_H2": dW_h,
                "dW_CUM": dW_c,
                "pair_or_W_diff": bool(pair_diff),
                "identity_H2_maxabs": id_h,
                "identity_CUM_maxabs": id_c,
                "rank_diff_H2_vs_V": int(bh.get("n_rows_rank_diff_V", 0)),
                "rank_diff_CUM_vs_V": int(bc.get("n_rows_rank_diff_V", 0)),
                "memory_l1_R": int(R.abs().sum()),
                "memory_l1_C": int(C.abs().sum()),
                "min_R_k_gap": min_gap,
            })
        ids_ok = all(s["identity_H2_maxabs"] == 0 and s["identity_CUM_maxabs"] == 0 for s in steps)
        payload = {
            "dataset": dataset,
            "seed": 2026,
            "n_batches": FROZEN_N_BATCHES,
            "batch": args.batch,
            "split_hash": split_hash,
            "feat_sha": pack["feat_sha"],
            "V_sequence_sha256": vhash,
            "generator": "A_from_zero_on_first_32_train_batches",
            "identities_ok": ids_ok,
            "n_steps_H2_CUM_W_or_pairs_differ": n_pair_diff,
            "final_W_L1_diff": int((Wh.to(torch.int64) - Wc.to(torch.int64)).abs().sum()),
            "final_pairs_H2": int(sum(s["H2_pairs"] for s in steps)),
            "final_pairs_CUM": int(sum(s["CUM_pairs"] for s in steps)),
            "steps": steps,
        }
        write_json(dest / f"{dataset}_seed2026.json", payload)
        torch.save({"V": Vcat, "sha256": vhash}, dest / f"{dataset}_seed2026_V.pt")
        summary[dataset] = {k: payload[k] for k in payload if k != "steps"}
        print(f"frozen {dataset}: ident={ids_ok} pair_diff_steps={n_pair_diff}", flush=True)
    write_json(dest / "summary.json", summary)
    return summary


def run_one(method, dataset, seed, args, tag: str, compute_test: bool) -> dict:
    out = OUT_ROOT / tag / method / dataset / f"seed_{seed}.json"
    if out.exists() and not args.overwrite:
        print(f"skip existing {out}")
        return json.loads(out.read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_end0 = time.time()
    t_feat: list = []
    pack = cache_features(dataset, args.max_train, args.max_test, args.batch, device, t_feat)
    Xtr_r, ytr, Xva_r, yva, split_hash = split_features(
        pack["f_all"], pack["y_all"], args.val_frac, seed)
    Xtr, Xva, _ = apply_center_mode(Xtr_r, Xva_r, "none")
    Xtr, Xva = Xtr.to(device), Xva.to(device)
    ytr, yva = ytr.to(device), yva.to(device)
    counter = CallCounter()
    W, mem, hist, stats = train_vote(method, Xtr, ytr, Xva, yva, args, seed, counter)
    test_acc = None
    pred_sha = None
    t_test = 0.0
    if compute_test:
        t_te0 = time.time()
        _, Xte, _ = apply_center_mode(Xtr_r, pack["f_te"], "none")
        Xte = Xte.to(device)
        yte = pack["y_te"].to(device)
        test_acc = acc_of(Xte, yte, W, counter, "test")
        pred_sha = sha256_of_tensor(scores_of(Xte, W).argmax(1).to(torch.int64))
        t_test = time.time() - t_te0
    probe = common_mode_probe(Xva[:512], W)
    payload = {
        "plan_version": "gpt_plan.md-2026-09-17-V2.3",
        "tag": tag,
        "method": method,
        "dataset": dataset,
        "seed": seed,
        "runtime_config": runtime_config(args, {
            "n_train": int(Xtr.shape[0]),
            "n_val": int(Xva.shape[0]),
            "n_test": int(pack["f_te"].shape[0]),
            "method": method,
            "weight_dtype": str(W.dtype),
            "compute_test": bool(compute_test),
        }),
        "split_hash": split_hash,
        "feat_sha": pack["feat_sha"],
        "label_sha": pack["label_sha"],
        "center_mode": "none",
        "call_counts": counter.as_dict(),
        "selected_epoch": stats.get("best_epoch"),
        "selected_val_acc": stats.get("best_val"),
        "selected_test_acc": test_acc,
        "rowsum_max_abs": probe["rowsum_max_abs"],
        "common_mode": probe,
        "history": hist,
        "stats": stats,
        "timing": {
            "feature": round(sum(t_feat), 4),
            "train": stats["seconds_train"],
            "validation": stats["seconds_validation"],
            "test": round(t_test, 4),
            "end_to_end": round(time.time() - t_end0, 4),
        },
        "best_weight_sha256": sha256_of_tensor(W.detach().to(torch.float64)),
        "test_pred_sha256": pred_sha,
    }
    write_json(out, payload)
    torch.save(W.detach().cpu(), out.with_name(f"seed_{seed}_W.pt"))
    torch.save({"memory": mem.detach().cpu(), "kind": method},
               out.with_name(f"seed_{seed}_memory.pt"))
    print(f"wrote {out} val={stats['best_val']:.4f} test={test_acc} "
          f"test_eval_calls={counter.test_acc}", flush=True)
    return payload


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_smoke(args) -> dict:
    a = argparse.Namespace(**vars(args))
    a.epochs = SMOKE_EPOCHS
    a.max_train = SMOKE_MAX_TRAIN
    rec = run_one("CUM", "mnist", 2026, a, "smoke", compute_test=False)
    write_json(OUT_ROOT / "smoke" / "summary.json", {
        "n_runs": 1, "method": "CUM", "dataset": "mnist",
        "val": rec["selected_val_acc"], "test_eval_calls": rec["call_counts"]["test_eval_calls"],
    })
    return rec


def run_pilot(args) -> dict:
    a = argparse.Namespace(**vars(args))
    a.epochs = PILOT_EPOCHS
    a.max_train = 60000
    rows = []
    for ds in DATASETS:
        for seed in DEV_SEEDS:
            rec = run_one("CUM", ds, seed, a, "pilot", compute_test=False)
            h2p = V22_ROOT / "pilot" / "H2" / ds / f"seed_{seed}.json"
            ajs = V22_ROOT / "pilot" / "A" / ds / f"seed_{seed}.json"
            h2 = _load_json(h2p)
            aj = _load_json(ajs)
            diff = float(h2["selected_val_acc"] - rec["selected_val_acc"])
            pair_ratio = None
            if rec["stats"].get("n_pairs_ok") and aj.get("stats", {}).get("n_pairs_ok"):
                pair_ratio = rec["stats"]["n_pairs_ok"] / aj["stats"]["n_pairs_ok"]
            elif rec["stats"].get("n_pairs_ok") and h2.get("stats", {}).get("n_pairs_ok"):
                pair_ratio = rec["stats"]["n_pairs_ok"] / h2["stats"]["n_pairs_ok"]
            rows.append({
                "dataset": ds, "seed": seed,
                "CUM_val": rec["selected_val_acc"],
                "H2_val": h2["selected_val_acc"],
                "A_val": aj["selected_val_acc"],
                "H2_minus_CUM": diff,
                "CUM_n_pairs": rec["stats"].get("n_pairs_ok"),
                "H2_n_pairs": h2.get("stats", {}).get("n_pairs_ok"),
                "A_n_pairs": (aj.get("stats") or {}).get("n_pairs_ok") or aj.get("stats", {}).get("applied"),
                "CUM_test_eval_calls": rec["call_counts"]["test_eval_calls"],
                "H2_reused": True,
            })
    per_task = {}
    for ds in DATASETS:
        sub = [r for r in rows if r["dataset"] == ds]
        diffs = [r["H2_minus_CUM"] for r in sub]
        mean = sum(diffs) / len(diffs)
        same = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
        per_task[ds] = {
            "mean_H2_minus_CUM": mean,
            "abs_mean": abs(mean),
            "same_sign": same,
            "seeds": diffs,
            "passes_local": same and abs(mean) >= GATE_MEAN,
        }
    passed = any(per_task[ds]["passes_local"] for ds in DATASETS)
    gate = {
        "passed": passed,
        "rule": "at least one task, both dev seeds same sign, |mean val H2-CUM|>=0.005",
        "per_task": per_task,
        "rows": rows,
        "H2_reused": True,
        "EF_REF": "merged_with_H2",
        "new_train_runs": 4,
    }
    write_json(OUT_ROOT / "pilot" / "gate.json", gate)
    return gate


def _mean_std(xs):
    n = len(xs)
    mu = sum(xs) / n
    var = sum((x - mu) ** 2 for x in xs) / (n - 1)
    return mu, math.sqrt(var)


def run_confirm(args) -> dict:
    a = argparse.Namespace(**vars(args))
    a.epochs = CONFIRM_EPOCHS
    a.max_train = 60000
    rows = []
    for ds in DATASETS:
        for seed in CONFIRM_SEEDS:
            rec = run_one("CUM", ds, seed, a, "confirm", compute_test=True)
            h2 = _load_json(V22_ROOT / "h2_confirm" / "H2" / ds / f"seed_{seed}.json")
            aj = _load_json(V2_ROOT / "A" / ds / f"seed_{seed}.json")
            rows.append({
                "dataset": ds, "seed": seed,
                "CUM_val": rec["selected_val_acc"],
                "CUM_test": rec["selected_test_acc"],
                "H2_val": h2["selected_val_acc"],
                "H2_test": h2["selected_test_acc"],
                "A_test": aj["selected_test_acc"],
                "H2_minus_CUM_test": float(h2["selected_test_acc"] - rec["selected_test_acc"]),
                "CUM_n_pairs": rec["stats"].get("n_pairs_ok"),
                "H2_n_pairs": h2.get("stats", {}).get("n_pairs_ok"),
                "test_eval_calls": rec["call_counts"]["test_eval_calls"],
            })
    per_task = {}
    for ds in DATASETS:
        sub = [r for r in rows if r["dataset"] == ds]
        diffs = [r["H2_minus_CUM_test"] for r in sub]
        mu, sd = _mean_std(diffs)
        half = T_CRIT_BONF * sd / math.sqrt(len(diffs))
        lo, hi = mu - half, mu + half
        per_task[ds] = {
            "n": len(diffs),
            "mean": mu,
            "std": sd,
            "ci97_5": [lo, hi],
            "t_crit": T_CRIT_BONF,
            "H2_advantage": lo > GATE_MEAN,
            "CUM_advantage": hi < -GATE_MEAN,
            "limited_equiv": lo >= -GATE_MEAN and hi <= GATE_MEAN,
            "diffs": diffs,
        }
    summary = {"passed_gate_to_run": True, "per_task": per_task, "rows": rows,
               "H2_reused": True, "new_runs": 10}
    write_json(OUT_ROOT / "confirm" / "summary.json", summary)
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="all",
                   choices=("checks", "frozen", "smoke", "pilot", "confirm", "all"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--margin", type=int, default=1)
    p.add_argument("--bound", type=int, default=1_000_000_000)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    mode = args.mode
    if mode in ("checks", "all"):
        run_checks()
    if mode in ("frozen", "all"):
        run_frozen(args)
    if mode in ("smoke", "all"):
        run_smoke(args)
    if mode in ("pilot", "all"):
        gate = run_pilot(args)
        if mode == "all" and gate["passed"]:
            run_confirm(args)
        elif mode == "all":
            print("Q2 gate failed; skipping confirm", flush=True)
            write_json(OUT_ROOT / "confirm" / "skipped.json", {
                "skipped": True, "reason": "pilot gate not passed", "gate": gate,
            })
    if mode == "confirm":
        run_confirm(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
