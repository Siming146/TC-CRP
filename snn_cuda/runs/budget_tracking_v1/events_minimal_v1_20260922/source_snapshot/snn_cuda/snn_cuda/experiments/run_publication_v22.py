"""V2.2 publication_v22：修正协议、H1 int64 诊断、检查后训练。

产物只写 ``runs/publication_v22/``，不覆盖 ``runs/novelty_v2/``。
H1 是诊断基线；方法 A 保持稳定参照。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from snn_cuda.encoding import quantized_latency_first
from snn_cuda.experiments.conserved_ttfs import git_commit, sha256_of_tensor
from snn_cuda.data import make_image_loaders
from snn_cuda.features import apply_center_mode
from snn_cuda.pairing import apply_pairs, topk_pairs

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
OUT_ROOT = ROOT / "runs" / "publication_v22"
V2_ROOT = ROOT / "runs" / "novelty_v2"
PROTOCOL_PATH = OUT_ROOT / "protocol.json"
HASH_FILES = (
    Path(__file__),
    Path(__file__).resolve().parents[1] / "pairing.py",
    Path(__file__).resolve().parents[1] / "encoding.py",
    Path(__file__).resolve().parents[1] / "data.py",
    Path(__file__).resolve().parent / "conserved_ttfs.py",
    Path(__file__).resolve().parent / "run_novelty_v2.py",
)

T_MAX = 1024
N_LEVELS = 256
BRIGHT_FIRST = True
N_OUT = 10
LOADER_SEED = 1701
VAL_PEEL = 1000
ENCODING_NAME = "quantized_latency_first"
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
FROZEN_N_BATCHES = 8


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _git_dirty() -> str:
    try:
        r = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO),
            capture_output=True, text=True, timeout=10)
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


def unique_argmax_acc(S: torch.Tensor, y: torch.Tensor) -> float:
    best = S.max(dim=1).values
    uniq = (S == best.unsqueeze(1)).sum(dim=1) == 1
    return float(((S.argmax(1) == y) & uniq).float().mean())


def scores_of(X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    return X.to(torch.float64) @ W.to(torch.float64).t()


class CallCounter:
    def __init__(self) -> None:
        self.val_acc = 0
        self.test_acc = 0
        self.unlabeled_score = 0

    def as_dict(self) -> dict:
        return {
            "val_acc_calls": self.val_acc,
            "test_eval_calls": self.test_acc,
            "unlabeled_score_calls": self.unlabeled_score,
        }


def acc_of(X, y, W, counter: CallCounter | None = None, split: str = "val") -> float:
    if counter is not None:
        if split == "test":
            counter.test_acc += 1
        elif split == "val":
            counter.val_acc += 1
        else:
            counter.unlabeled_score += 1
    return unique_argmax_acc(scores_of(X, W), y)


def empty_budget() -> dict:
    return {
        "raw_proposal_l1": 0,
        "final_update_l1": 0,
        "n_pairs_ok": 0,
        "nnz_coords": 0,
    }


def add_budget(dst: dict, src: dict) -> None:
    for k in empty_budget():
        dst[k] = dst.get(k, 0) + src[k]


def h1_update_from_V(V: torch.Tensor) -> torch.Tensor:
    """U_c = d * V_c - sum_j V_cj（后项广播）。输入输出均为 int64。"""
    v = V.to(torch.int64)
    d = v.shape[1]
    return d * v - v.sum(dim=1, keepdim=True)


def vote_batch(Xb, yb, W, margin):
    n_out, d = W.shape
    S = scores_of(Xb, W)
    s_y = S.gather(1, yb.view(-1, 1)).squeeze(1)
    sm = S.clone()
    sm.scatter_(1, yb.view(-1, 1), float("-inf"))
    rival, yhat = sm.max(1)
    bad = s_y <= rival + (margin - 1)
    V = torch.zeros(n_out, d, dtype=torch.int64, device=Xb.device)
    if not bool(bad.any()):
        return V, 0, 1, yhat, bad
    qv = Xb[bad].to(torch.int64)
    V.index_add_(0, yb[bad], qv)
    V.index_add_(0, yhat[bad], -qv)
    return V, int(bad.sum()), 0, yhat, bad


def independent_pm(v, k):
    if not bool(v.any()):
        z = v.new_zeros((0,), dtype=torch.long)
        return z, z
    order = torch.argsort(v, descending=True, stable=True)
    pos = order[v[order] > 0][:k]
    rev = torch.flip(order, dims=[0])
    neg = rev[v[rev] < 0][:k]
    return pos, neg


def split_features(f_all, y_all, val_frac, split_seed):
    nv = int(f_all.shape[0] * val_frac)
    g = torch.Generator().manual_seed(int(split_seed))
    pv = torch.randperm(f_all.shape[0], generator=g)
    vi, ti = pv[:nv], pv[nv:]
    return f_all[ti], y_all[ti], f_all[vi], y_all[vi], sha256_of_tensor(pv.to(torch.int64))


def encoding_identity() -> dict:
    enc_path = Path(__file__).resolve().parents[1] / "encoding.py"
    return {
        "name": ENCODING_NAME,
        "t_max": T_MAX,
        "n_levels": N_LEVELS,
        "bright_first": BRIGHT_FIRST,
        "silent_sentinel": T_MAX,
        "encoding_py_sha256": file_sha256(enc_path),
    }


def cache_key(dataset: str, max_train: int, max_test: int) -> dict:
    return {
        "dataset": dataset,
        "max_train": int(max_train),
        "max_test": int(max_test),
        "loader_seed": LOADER_SEED,
        "val_peel": VAL_PEEL,
        "dim": 784,
        "encoding": encoding_identity(),
    }


def _encode_loader(loader, limit):
    fs, ys, seen = [], [], 0
    for counts, labels in loader:
        f = quantized_latency_first(counts, T_MAX, n_levels=N_LEVELS, bright_first=BRIGHT_FIRST)
        fs.append(f.to(torch.int32).cpu())
        ys.append(labels.cpu())
        seen += counts.shape[0]
        if seen >= limit:
            break
    return torch.cat(fs)[:limit], torch.cat(ys)[:limit]


def cache_features(dataset, max_train, max_test, batch, device, t_feature: list):
    ident = cache_key(dataset, max_train, max_test)
    ident_s = json.dumps(ident, sort_keys=True)
    ident_h = hashlib.sha256(ident_s.encode()).hexdigest()[:16]
    path = OUT_ROOT / "features" / f"{dataset}_n{max_train}_{ident_h}.pt"
    meta_path = path.with_suffix(".identity.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if path.exists() and meta_path.exists():
        try:
            pack = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            pack = torch.load(path, map_location="cpu")
        t_feature.append(time.time() - t0)
        return pack
    loaders = make_image_loaders(dataset, batch_size=batch, v_max=255,
                                 max_train=max_train, seed=LOADER_SEED)
    f_all, y_all = _encode_loader(loaders["train"], max_train)
    f_te, y_te = _encode_loader(loaders["test"], max_test)
    pack = {
        "f_all": f_all, "y_all": y_all, "f_te": f_te, "y_te": y_te,
        "feat_sha": sha256_of_tensor(f_all),
        "label_sha": sha256_of_tensor(y_all.to(torch.int64)),
        "test_feat_sha": sha256_of_tensor(f_te),
        "test_label_sha": sha256_of_tensor(y_te.to(torch.int64)),
        "order_sha": sha256_of_tensor(torch.arange(f_all.shape[0], dtype=torch.int64)),
        "dim": int(f_all.shape[1]),
        "identity": ident,
        "device_note": device,
    }
    torch.save(pack, path)
    meta_path.write_text(json.dumps({
        "identity": ident,
        "feat_sha": pack["feat_sha"],
        "label_sha": pack["label_sha"],
        "test_feat_sha": pack["test_feat_sha"],
        "test_label_sha": pack["test_label_sha"],
        "n_train_pool": int(f_all.shape[0]),
        "n_test": int(f_te.shape[0]),
        "dim": int(f_all.shape[1]),
    }, indent=2) + "\n", encoding="utf-8")
    t_feature.append(time.time() - t0)
    return pack


def compare_v2_feature_cache(dataset: str, pack: dict) -> dict:
    old = V2_ROOT / "features" / f"{dataset}_n60000.pt"
    out = {"v2_path_exists": old.exists(), "match": False}
    if not old.exists():
        return out
    try:
        prev = torch.load(old, map_location="cpu", weights_only=False)
    except TypeError:
        prev = torch.load(old, map_location="cpu")
    out["v2_feat_sha"] = prev.get("feat_sha") or sha256_of_tensor(prev["f_all"])
    out["new_feat_sha"] = pack["feat_sha"]
    out["match"] = out["v2_feat_sha"] == out["new_feat_sha"]
    if "y_all" in prev:
        out["label_match"] = sha256_of_tensor(prev["y_all"].to(torch.int64)) == pack["label_sha"]
    return out


def declared_protocol() -> dict:
    return {
        "plan_version": "gpt_plan.md-2026-09-16-V2.2",
        "stage": "S1-frozen",
        "gate": "diagnostic-only",
        "identity": {
            "feature_source": "raw_ttfs",
            "hidden": False,
            "center_mode": "none",
            "decision": "unique_max_argmax",
            "main_method": "A",
            "h1_role": "integer_zerosum_diagnostic_neighbor",
        },
        "encoding": encoding_identity(),
        "data": {
            "datasets": list(DATASETS),
            "max_train": 60000,
            "max_test": 10000,
            "val_frac": 0.1,
            "loader_seed": LOADER_SEED,
            "loader_val_peel": VAL_PEEL,
        },
        "seeds": {
            "dev": list(DEV_SEEDS),
            "confirm": list(CONFIRM_SEEDS),
            "rule": "master seed fills split and batch order; no extra seeds",
        },
        "method_A": {
            "pairing": "topk",
            "bound": 1_000_000_000,
            "pairs": 128,
            "margin": 1,
            "dtype_weights": "int32",
            "score_matmul": "float64",
            "batch": 128,
        },
        "method_H1": {
            "formula": "U_c = d*V_c - sum_j(V_cj); W += U",
            "dtype_weights": "int64",
            "no_unit_pair_cap": True,
            "no_k_cap": True,
            "no_clip_no_lr": True,
            "score_matmul": "float64",
            "batch": 128,
            "margin": 1,
        },
        "budget_fields": [
            "raw_proposal_l1", "final_update_l1", "n_pairs_ok", "nnz_coords",
        ],
        "timing_fields": [
            "feature", "train", "validation", "test", "probe", "transfer", "end_to_end",
        ],
        "selection": {
            "metric": "val_acc unique-max argmax",
            "test": "restore best-val weights; evaluate test once via counter",
        },
        "gate_s2": {
            "mean_val_lift": GATE_MEAN,
            "both_dev_seeds_same_sign_per_task": True,
            "pilot_epochs": PILOT_EPOCHS,
            "confirm_epochs": CONFIRM_EPOCHS,
            "max_pilot_runs": 8,
            "max_confirm_runs": 10,
            "locked": True,
        },
        "output_root": "snn_cuda/runs/publication_v22",
        "do_not_overwrite": ["snn_cuda/runs/novelty_v2", "iclr_paper", "iclr2027"],
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def freeze_protocol() -> dict:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    proto = declared_protocol()
    write_json(PROTOCOL_PATH, proto)
    snapshot_sources()
    proto_hash = file_sha256(PROTOCOL_PATH)
    (OUT_ROOT / "protocol.sha256").write_text(proto_hash + "\n")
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
        "note": "runtime_config is captured at process time; not copied as the sole truth from a mutable protocol.json",
    }
    if extra:
        cfg.update(extra)
    return cfg


def apply_A(W: torch.Tensor, V: torch.Tensor, k: int, bound: int) -> dict:
    bud = empty_budget()
    active = (V != 0).any(dim=1).nonzero(as_tuple=False).view(-1).tolist()
    for c in active:
        v = V[c]
        k_eff = min(k, v.numel())
        bud["raw_proposal_l1"] += 2 * k_eff
        before = W[c].clone()
        plus, minus = topk_pairs(v, W[c].to(torch.int32), bound, k)
        plus, minus = plus.to(W.device), minus.to(W.device)
        n_ok = apply_pairs(W[c], plus, minus, bound)
        delta = W[c].to(torch.int64) - before.to(torch.int64)
        bud["n_pairs_ok"] += n_ok
        bud["final_update_l1"] += int(delta.abs().sum())
        bud["nnz_coords"] += int((delta != 0).sum())
    return bud


def apply_B(W: torch.Tensor, V: torch.Tensor, k: int) -> dict:
    bud = empty_budget()
    active = (V != 0).any(dim=1).nonzero(as_tuple=False).view(-1).tolist()
    for c in active:
        plus, minus = independent_pm(V[c], k)
        plus, minus = plus.to(W.device), minus.to(W.device)
        before = W[c].clone()
        if plus.numel():
            W[c, plus] = W[c, plus] + 1
        if minus.numel():
            W[c, minus] = W[c, minus] - 1
        delta = W[c].to(torch.int64) - before.to(torch.int64)
        n = int(plus.numel() + minus.numel())
        bud["raw_proposal_l1"] += n
        bud["final_update_l1"] += int(delta.abs().sum())
        bud["nnz_coords"] += int((delta != 0).sum())
    return bud


def apply_C(W: torch.Tensor, V: torch.Tensor, k: int) -> dict:
    """W 为 float64。final_update_l1 含减均值投影。"""
    bud = empty_budget()
    active = (V != 0).any(dim=1).nonzero(as_tuple=False).view(-1).tolist()
    for c in active:
        plus, minus = independent_pm(V[c], k)
        plus, minus = plus.to(W.device), minus.to(W.device)
        before = W[c].clone()
        if plus.numel():
            W[c, plus] = W[c, plus] + 1.0
        if minus.numel():
            W[c, minus] = W[c, minus] - 1.0
        raw = int(plus.numel() + minus.numel())
        W[c] = W[c] - W[c].mean()
        delta = W[c] - before
        bud["raw_proposal_l1"] += raw
        bud["final_update_l1"] += float(delta.abs().sum().item())
        bud["nnz_coords"] += int((delta.abs() > 0).sum())
    return bud


def apply_H1(W: torch.Tensor, V: torch.Tensor) -> dict:
    U = h1_update_from_V(V)
    before = W.clone()
    W += U
    delta = W - before
    return {
        "raw_proposal_l1": int(U.abs().sum()),
        "final_update_l1": int(delta.abs().sum()),
        "n_pairs_ok": 0,
        "nnz_coords": int((U != 0).sum()),
        "rowsum_U_max_abs": int(U.sum(1).abs().max()),
    }


def apply_H2(W: torch.Tensor, R: torch.Tensor, V: torch.Tensor, k: int, bound: int) -> dict:
    """成对 ±1 的误差反馈。

    与 A 相同的违例行（V 非零）上至多 k 对，用来配平成功对数。
    排序键是残差 R：先 R ← R+U，再按 R 选对，W 做 ±1，R ← R−ΔW。
    """
    U = h1_update_from_V(V)
    R += U
    bud = empty_budget()
    active = (V != 0).any(dim=1).nonzero(as_tuple=False).view(-1).tolist()
    n_eq = n_diff = 0
    for c in active:
        k_eff = min(k, int(V.shape[1]))
        bud["raw_proposal_l1"] += 2 * k_eff
        before = W[c].clone()
        plus, minus = topk_pairs(R[c], W[c].to(torch.int32), bound, k)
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
        R[c] = R[c] - delta
        bud["n_pairs_ok"] += n_ok
        bud["final_update_l1"] += int(delta.abs().sum())
        bud["nnz_coords"] += int((delta != 0).sum())
    bud["n_active_rows"] = len(active)
    bud["n_rows_rank_eq_V"] = n_eq
    bud["n_rows_rank_diff_V"] = n_diff
    return bud


def hinge_and_margin(Xb, yb, W, margin: int) -> dict:
    S = scores_of(Xb, W)
    s_y = S.gather(1, yb.view(-1, 1)).squeeze(1)
    sm = S.clone()
    sm.scatter_(1, yb.view(-1, 1), float("-inf"))
    rival, yhat = sm.max(1)
    gap = s_y - rival
    hinge = torch.relu((margin) + rival - s_y)
    return {
        "mean_hinge": float(hinge.mean()),
        "n_viol": int((s_y <= rival + (margin - 1)).sum()),
        "mean_margin": float(gap.mean()),
        "mean_true_score": float(s_y.mean()),
        "yhat": yhat,
    }


def bits_signed(max_abs: int) -> int:
    if max_abs <= 0:
        return 1
    return int(math.ceil(math.log2(max_abs + 1))) + 1


def score_ulp_estimate(max_abs_w: float, t_max: int = T_MAX, d: int = 784) -> float:
    mag = max(1.0, float(max_abs_w) * float(t_max) * float(d))
    return mag * (2.0 ** -52)


def train_vote(method: str, Xtr, ytr, Xval, yval, args, order_seed: int, counter: CallCounter):
    """训练函数不接收测试集。"""
    n_out, d = N_OUT, Xtr.shape[1]
    dev = Xtr.device
    if method == "H1":
        W = torch.zeros(n_out, d, dtype=torch.int64, device=dev)
    elif method == "C":
        W = torch.zeros(n_out, d, dtype=torch.float64, device=dev)
    else:
        W = torch.zeros(n_out, d, dtype=torch.int32, device=dev)
    perm_gen = torch.Generator(device="cpu")
    perm_gen.manual_seed(int(order_seed))
    k, margin, bound = args.pairs, args.margin, args.bound
    R = torch.zeros(n_out, d, dtype=torch.int64, device=dev) if method == "H2" else None
    hist, best = [], (-1.0, None, 0)
    tot = empty_budget()
    t_train = t_val = 0.0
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
            if method == "A":
                b = apply_A(W, V, k, bound)
            elif method == "B":
                b = apply_B(W, V, k)
            elif method == "C":
                b = apply_C(W, V, k)
            elif method == "H1":
                b = apply_H1(W, V)
            elif method == "H2":
                b = apply_H2(W, R, V, k, bound)
                rank_diff += int(b.get("n_rows_rank_diff_V", 0))
            else:
                raise ValueError(method)
            add_budget(ep_bud, b)
        t_train += time.time() - t0
        t1 = time.time()
        va = acc_of(Xval, yval, W, counter, "val")
        t_val += time.time() - t1
        rs = float(W.to(torch.float64).sum(1).abs().max().item())
        max_abs = int(W.to(torch.float64).abs().max().item())
        if va > best[0]:
            best = (va, W.clone(), ep)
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
            **ep_bud,
        }
        if R is not None:
            rec["residual_l1"] = int(R.abs().sum())
            rec["residual_rowsum_max_abs"] = int(R.sum(1).abs().max())
            rec["residual_max_abs"] = int(R.abs().max())
            rec["n_rows_rank_diff_V"] = rank_diff
        hist.append(rec)
        add_budget(tot, ep_bud)
        print(f"  [{method}] ep {ep:>3}: val={va:.4f} L1f={ep_bud['final_update_l1']} "
              f"viol={vi} |W|={max_abs} ({rec['train_seconds']:.1f}s)", flush=True)
    stats = {
        "best_epoch": best[2],
        "best_val": best[0],
        **tot,
        "seconds_train": round(t_train, 4),
        "seconds_validation": round(t_val, 4),
    }
    return best[1], hist, stats


def common_mode_probe(X, W, cs=(1.0, 10.0, 100.0)):
    Xf = X.to(torch.float64)
    S0 = scores_of(Xf, W)
    out = {}
    for c in cs:
        out[str(c)] = float((scores_of(Xf + c, W) - S0).abs().max())
    out["rowsum_max_abs"] = float(W.to(torch.float64).sum(1).abs().max())
    return out


def run_one(method, dataset, seed, args, tag: str):
    out = OUT_ROOT / tag / method / dataset / f"seed_{seed}.json"
    if out.exists() and not args.overwrite:
        print(f"skip existing {out}")
        return json.loads(out.read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_end0 = time.time()
    t_feat: list = []
    pack = cache_features(dataset, args.max_train, args.max_test, args.batch, device, t_feat)
    feat_vs_v2 = compare_v2_feature_cache(dataset, pack) if args.max_train >= 60000 else {"skipped": True}
    Xtr_r, ytr, Xva_r, yva, split_hash = split_features(
        pack["f_all"], pack["y_all"], args.val_frac, seed)
    Xtr, Xva, _ = apply_center_mode(Xtr_r, Xva_r, "none")
    Xtr, Xva = Xtr.to(device), Xva.to(device)
    ytr, yva = ytr.to(device), yva.to(device)
    counter = CallCounter()
    W, hist, stats = train_vote(method, Xtr, ytr, Xva, yva, args, seed, counter)
    t_te0 = time.time()
    _, Xte, _ = apply_center_mode(Xtr_r, pack["f_te"], "none")
    Xte = Xte.to(device)
    yte = pack["y_te"].to(device)
    test_acc = acc_of(Xte, yte, W, counter, "test")
    t_test = time.time() - t_te0
    pred = scores_of(Xte, W).argmax(1)
    t_pr0 = time.time()
    probe = common_mode_probe(Xte[:512], W)
    t_probe = time.time() - t_pr0
    payload = {
        "plan_version": "gpt_plan.md-2026-09-16-V2.2",
        "tag": tag,
        "method": method,
        "dataset": dataset,
        "seed": seed,
        "runtime_config": runtime_config(args, {
            "n_train": int(Xtr.shape[0]),
            "n_val": int(Xva.shape[0]),
            "n_test": int(Xte.shape[0]),
            "method": method,
            "weight_dtype": str(W.dtype),
        }),
        "split_hash": split_hash,
        "feat_sha": pack["feat_sha"],
        "label_sha": pack["label_sha"],
        "feature_vs_novelty_v2": feat_vs_v2,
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
            "probe": round(t_probe, 4),
            "transfer": 0.0,
            "end_to_end": round(time.time() - t_end0, 4),
        },
        "best_weight_sha256": sha256_of_tensor(W.detach().to(torch.float64)),
        "test_pred_sha256": sha256_of_tensor(pred.to(torch.int64)),
    }
    write_json(out, payload)
    torch.save(W.detach().cpu(), out.with_name(f"seed_{seed}_W.pt"))
    print(f"wrote {out} val={stats['best_val']:.4f} test={test_acc:.4f} "
          f"test_eval_calls={counter.test_acc}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# S1 checks
# ---------------------------------------------------------------------------
def _check_hand() -> dict:
    d = 4
    v = torch.tensor([[8, 3, 1, -2]], dtype=torch.int64)
    U = h1_update_from_V(v)
    expect = d * v - v.sum(1, keepdim=True)
    ok = bool(torch.equal(U, expect)) and int(U.sum()) == 0
    # audit: A would pick (1,0,0,-1); H1 is (22,2,-6,-18)
    return {
        "name": "hand_integer",
        "ok": ok,
        "U": U.tolist(),
        "expect": expect.tolist(),
        "rowsum": int(U.sum()),
        "note": "v=(8,3,1,-2); U=d v - sum(v); not a ±1 pair",
    }


def _check_random_rowsum() -> dict:
    g = torch.Generator().manual_seed(2026)
    V = torch.randint(-50, 51, (10, 784), generator=g, dtype=torch.int64)
    U = h1_update_from_V(V)
    rs = U.sum(1)
    ok = bool((rs == 0).all()) and U.dtype == torch.int64
    return {"name": "random_rowsum", "ok": ok, "rowsum_max_abs": int(rs.abs().max())}


def _check_overflow_bound() -> dict:
    batch, t_max, d, epochs, n_batch = 128, 1024, 784, 100, 415
    vmax = batch * t_max
    row_sum_max = batch * t_max * d
    u_el = d * vmax + row_sum_max
    w_el = u_el * epochs * n_batch
    int64_max = 2 ** 63 - 1
    ok = w_el < int64_max
    return {
        "name": "overflow_bound",
        "ok": ok,
        "per_batch_u_element_bound": u_el,
        "hundred_epoch_w_element_bound": w_el,
        "int64_max": int64_max,
        "score_ulp_at_bound": score_ulp_estimate(w_el),
        "note": "int64 storage is safe; float64 scores may lose units when |W| is huge",
    }


def _check_budget_logs() -> dict:
    d, k, bound = 8, 2, 1_000_000_000
    V = torch.zeros(2, d, dtype=torch.int64)
    V[0] = torch.tensor([8, 3, 1, -2, 0, 0, 0, 0], dtype=torch.int64)
    Wa = torch.zeros(2, d, dtype=torch.int32)
    Wb = Wa.clone()
    Wc = Wa.to(torch.float64)
    Wh = Wa.to(torch.int64)
    ba = apply_A(Wa, V, k, bound)
    bb = apply_B(Wb, V, k)
    bc = apply_C(Wc, V, k)
    bh = apply_H1(Wh, V)
    da = int(Wa.to(torch.int64).abs().sum())
    db = int(Wb.to(torch.int64).abs().sum())
    dh = int(Wh.abs().sum())
    ok = (ba["final_update_l1"] == da and bb["final_update_l1"] == db
          and bh["final_update_l1"] == dh and bh["rowsum_U_max_abs"] == 0
          and ba["n_pairs_ok"] == k)
    # H1 vs mean-center: U/d == V - mean
    U = h1_update_from_V(V)
    centered = V.to(torch.float64) - V.to(torch.float64).mean(1, keepdim=True)
    rel = float(((U.to(torch.float64) / d) - centered).abs().max())
    ok = ok and rel < 1e-12
    return {
        "name": "budget_and_direction",
        "ok": ok,
        "A": ba, "B": bb, "C": bc, "H1": bh,
        "H1_over_d_vs_center_maxabs": rel,
        "A_delta": Wa[0].tolist(),
        "H1_delta": Wh[0].tolist(),
    }


def _check_checkpoint_roundtrip() -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    W = torch.arange(N_OUT * 16, dtype=torch.int64, device=device).view(N_OUT, 16)
    X = torch.randint(0, 30, (32, 16), device=device)
    y = torch.arange(32, device=device) % N_OUT
    s0 = scores_of(X, W).cpu()
    path = OUT_ROOT / "checks" / "roundtrip_W.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(W.cpu(), path)
    W2 = torch.load(path, map_location=device)
    s1 = scores_of(X, W2).cpu()
    pred_ok = bool(torch.equal(s0, s1))
    # train signature isolation: train_vote.__code__.co_varnames has no Xte
    names = train_vote.__code__.co_varnames[:train_vote.__code__.co_argcount]
    isolated = "Xte" not in names and "test" not in names
    counter = CallCounter()
    acc_of(X, y, W, counter, "test")
    acc_of(X, y, W, counter, "test")
    return {
        "name": "checkpoint_and_isolation",
        "ok": pred_ok and isolated and counter.test_acc == 2,
        "scores_equal": pred_ok,
        "train_params": list(names),
        "test_counter": counter.test_acc,
    }


def _check_frozen_log_consistency(args) -> dict:
    """同一冻结 V 上 A/B/C/H1 的日志 L1 与真实 ΔW 一致。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_feat: list = []
    pack = cache_features("mnist", min(args.max_train, 2048), 256, args.batch, device, t_feat)
    Xtr, ytr, _, _, _ = split_features(pack["f_all"], pack["y_all"], 0.1, 2026)
    Xtr, ytr = Xtr.to(device), ytr.to(device)
    W0 = torch.zeros(N_OUT, Xtr.shape[1], dtype=torch.int32, device=device)
    # one dummy A step so W is nonzero, then freeze
    V, nvi, nns, _, _ = vote_batch(Xtr[: args.batch], ytr[: args.batch], W0, args.margin)
    if nns:
        # force a vote by using random W
        W0 = torch.randint(-3, 4, W0.shape, device=device, dtype=torch.int32)
        V, nvi, nns, _, _ = vote_batch(Xtr[: args.batch], ytr[: args.batch], W0, args.margin)
    copies = {
        "A": W0.clone(),
        "B": W0.clone(),
        "C": W0.to(torch.float64).clone(),
        "H1": W0.to(torch.int64).clone(),
    }
    logs = {
        "A": apply_A(copies["A"], V, args.pairs, args.bound),
        "B": apply_B(copies["B"], V, args.pairs),
        "C": apply_C(copies["C"], V, args.pairs),
        "H1": apply_H1(copies["H1"], V),
    }
    ok = True
    detail = {}
    for name, W1 in copies.items():
        delta = (W1.to(torch.float64) - W0.to(torch.float64)).abs().sum()
        logged = logs[name]["final_update_l1"]
        match = abs(float(delta) - float(logged)) <= 1e-6
        ok = ok and match
        detail[name] = {"logged": logged, "actual": float(delta), "match": match, **logs[name]}
    return {"name": "frozen_log_consistency", "ok": ok, "n_viol": nvi, "detail": detail}


def run_checks(args) -> dict:
    freeze_protocol()
    (OUT_ROOT / "checks").mkdir(parents=True, exist_ok=True)
    checks = [
        _check_hand(),
        _check_random_rowsum(),
        _check_overflow_bound(),
        _check_budget_logs(),
        _check_checkpoint_roundtrip(),
        _check_frozen_log_consistency(args),
    ]
    all_ok = all(c["ok"] for c in checks)
    payload = {
        "plan_version": "gpt_plan.md-2026-09-16-V2.2",
        "all_ok": all_ok,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "runtime_config": runtime_config(args),
        "checks": checks,
    }
    write_json(OUT_ROOT / "checks" / "summary.json", payload)
    for c in checks:
        write_json(OUT_ROOT / "checks" / f"{c['name']}.json", c)
        print(f"check {c['name']}: {'PASS' if c['ok'] else 'FAIL'}", flush=True)
    if not all_ok:
        raise SystemExit("S1 checks failed; not starting S2 training")
    return payload


def _check_h2_first_step_matches_A() -> dict:
    """R=0 时 R+U 与 V 同序，H2 第一步应与 A 相同。"""
    d, k, bound = 8, 2, 1_000_000_000
    V = torch.zeros(2, d, dtype=torch.int64)
    V[0] = torch.tensor([8, 3, 1, -2, 0, 0, 0, 0], dtype=torch.int64)
    Wa = torch.zeros(2, d, dtype=torch.int32)
    Wh = torch.zeros(2, d, dtype=torch.int32)
    R = torch.zeros(2, d, dtype=torch.int64)
    ba = apply_A(Wa, V, k, bound)
    bh = apply_H2(Wh, R, V, k, bound)
    U = h1_update_from_V(V)
    ok = (torch.equal(Wa, Wh)
          and ba["n_pairs_ok"] == bh["n_pairs_ok"]
          and int(R.sum().abs()) == 0
          and int((R - (U - Wh.to(torch.int64))).abs().max()) == 0
          and bh["n_rows_rank_eq_V"] == 1)
    return {
        "name": "h2_first_step_matches_A",
        "ok": bool(ok),
        "A": ba, "H2": bh,
        "W_equal": bool(torch.equal(Wa, Wh)),
        "R_rowsum": int(R.sum(1).abs().max()),
    }


def _check_h2_two_step_residual() -> dict:
    """第二步排序可与当前 V 不同；W 与 R 行和保持 0。"""
    d, k, bound = 16, 3, 1_000_000_000
    g = torch.Generator().manual_seed(2026)
    W = torch.zeros(3, d, dtype=torch.int32)
    R = torch.zeros(3, d, dtype=torch.int64)
    V1 = torch.randint(-20, 21, (3, d), generator=g, dtype=torch.int64)
    V1[2] = 0
    apply_H2(W, R, V1, k, bound)
    rs_w1 = int(W.to(torch.int64).sum(1).abs().max())
    rs_r1 = int(R.sum(1).abs().max())
    V2 = torch.randint(-20, 21, (3, d), generator=g, dtype=torch.int64)
    V2[0] = 0
    b2 = apply_H2(W, R, V2, k, bound)
    rs_w2 = int(W.to(torch.int64).sum(1).abs().max())
    rs_r2 = int(R.sum(1).abs().max())
    ok = rs_w1 == 0 and rs_r1 == 0 and rs_w2 == 0 and rs_r2 == 0 and b2["n_pairs_ok"] > 0
    return {
        "name": "h2_two_step_residual",
        "ok": bool(ok),
        "rowsum_W": [rs_w1, rs_w2],
        "rowsum_R": [rs_r1, rs_r2],
        "step2_rank_diff": b2["n_rows_rank_diff_V"],
        "step2_pairs": b2["n_pairs_ok"],
    }


def run_h2_checks() -> dict:
    """H2 专用检查。不改写 S1 的 protocol.json。"""
    dest = OUT_ROOT / "checks"
    dest.mkdir(parents=True, exist_ok=True)
    checks = [_check_h2_first_step_matches_A(), _check_h2_two_step_residual()]
    all_ok = all(c["ok"] for c in checks)
    payload = {"all_ok": all_ok, "checks": checks,
               "note": "does not rewrite S1 protocol.json"}
    write_json(dest / "h2_summary.json", payload)
    for c in checks:
        write_json(dest / f"{c['name']}.json", c)
        print(f"check {c['name']}: {'PASS' if c['ok'] else 'FAIL'}", flush=True)
    if not all_ok:
        raise SystemExit("H2 checks failed; not starting H2 training")
    proto = {
        "plan_version": "gpt_plan.md-2026-09-16-V2.2",
        "stage": "H2-pilot",
        "main_method": "A",
        "method_H2": {
            "name": "error_feedback_unit_pairs",
            "formula": "R += U; pair on R for rows with V!=0; W += ±1; R -= ΔW",
            "U": "d*V - sum(V)",
            "active_rows": "V nonzero, same as A, to match n_pairs_ok",
            "dtype_W": "int32",
            "dtype_R": "int64",
            "pairs": 128,
            "no_clip_no_lr": True,
        },
        "gate": {
            "mean_val_lift_vs_A": GATE_MEAN,
            "both_dev_seeds_same_sign_per_task": True,
            "n_pairs_ok_ratio_vs_A": [PAIR_RATIO_LO, PAIR_RATIO_HI],
            "pilot_epochs": PILOT_EPOCHS,
            "max_h2_runs": 4,
            "no_100_epoch_in_this_task": True,
            "locked": True,
        },
    }
    write_json(OUT_ROOT / "protocol_h2.json", proto)
    return payload


# ---------------------------------------------------------------------------
# S2 frozen step on historical A checkpoints (read-only)
# ---------------------------------------------------------------------------
def _load_v2_W(dataset: str, seed: int):
    path = V2_ROOT / "A" / dataset / f"seed_{seed}_W.pt"
    if not path.exists():
        return None
    try:
        W = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        W = torch.load(path, map_location="cpu")
    return W


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.reshape(-1).to(torch.float64), b.reshape(-1).to(torch.float64)
    na, nb = float(af.norm()), float(bf.norm())
    if na == 0 or nb == 0:
        return float("nan")
    return float((af @ bf) / (na * nb))


def run_frozen(args) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dest = OUT_ROOT / "frozen_step"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in DATASETS:
        t_feat: list = []
        pack = cache_features(dataset, 60000, 10000, args.batch, device, t_feat)
        feat_vs = compare_v2_feature_cache(dataset, pack)
        W_cpu = _load_v2_W(dataset, 2026)
        if W_cpu is None or not feat_vs.get("match"):
            rows.append({
                "dataset": dataset, "ok": False,
                "reason": "missing A checkpoint or feature hash mismatch; not mixing identities",
                "feature_vs_novelty_v2": feat_vs,
            })
            continue
        Xtr, ytr, _, _, split_hash = split_features(pack["f_all"], pack["y_all"], 0.1, 2026)
        Xtr, ytr = Xtr.to(device), ytr.to(device)
        W_a = W_cpu.to(device)
        perm_gen = torch.Generator(device="cpu")
        perm_gen.manual_seed(2026)
        perm = torch.randperm(Xtr.shape[0], generator=perm_gen).to(device)
        batch_rows = []
        for b_i in range(FROZEN_N_BATCHES):
            sl = slice(b_i * args.batch, (b_i + 1) * args.batch)
            idx = perm[sl]
            if idx.numel() == 0:
                break
            Xb, yb = Xtr[idx], ytr[idx]
            V, nvi, nns, _, bad = vote_batch(Xb, yb, W_a, args.margin)
            base = hinge_and_margin(Xb, yb, W_a, args.margin)
            yhat = base["yhat"]
            rec = {"batch_index": b_i, "n_viol": nvi, "no_signal": nns}
            if nns:
                rec["skipped"] = True
                batch_rows.append(rec)
                continue
            variants = {}
            Wa = W_a.clone()
            Wb = W_a.clone()
            Wc = W_a.to(torch.float64).clone()
            Wh = W_a.to(torch.int64).clone()
            logs = {
                "A": apply_A(Wa, V, args.pairs, args.bound),
                "B": apply_B(Wb, V, args.pairs),
                "C": apply_C(Wc, V, args.pairs),
                "H1": apply_H1(Wh, V),
            }
            dA = Wa.to(torch.float64) - W_a.to(torch.float64)
            dH = Wh.to(torch.float64) - W_a.to(torch.float64)
            l1_a = float(dA.abs().sum())
            l1_h = float(dH.abs().sum())
            scale = (l1_a / l1_h) if l1_h > 0 else 0.0
            Wh_scaled = W_a.to(torch.float64) + dH * scale
            for name, Wn in (("A", Wa), ("B", Wb), ("C", Wc), ("H1", Wh)):
                after = hinge_and_margin(Xb, yb, Wn, args.margin)
                dW = Wn.to(torch.float64) - W_a.to(torch.float64)
                dS = Xb.to(torch.float64) @ dW.t()
                sy = dS.gather(1, yb.view(-1, 1)).squeeze(1)
                sh = dS.gather(1, yhat.view(-1, 1)).squeeze(1)
                lin = float(((sh - sy)[bad]).mean()) if bool(bad.any()) else 0.0
                variants[name] = {
                    "after": {k: v for k, v in after.items() if k != "yhat"},
                    "log": {k: logs[name][k] for k in empty_budget()},
                    "actual_l1": float(dW.abs().sum()),
                    "log_matches_l1": abs(float(dW.abs().sum()) - float(logs[name]["final_update_l1"])) <= 1e-6,
                    "mean_linear_d_rival_minus_true_on_viol": lin,
                    "finite_d_hinge": after["mean_hinge"] - base["mean_hinge"],
                }
            variants["H1_scaled_to_A_l1"] = {
                "scale": scale,
                "note": "float diagnostic only; not an integer learner",
                "after": {k: v for k, v in hinge_and_margin(Xb, yb, Wh_scaled, args.margin).items() if k != "yhat"},
                "cosine_A_H1": cosine(dA, dH),
            }
            rec["variants"] = variants
            rec["base"] = {k: v for k, v in base.items() if k != "yhat"}
            batch_rows.append(rec)
        summary = {
            "dataset": dataset,
            "seed": 2026,
            "n_batches": len(batch_rows),
            "feature_vs_novelty_v2": feat_vs,
            "split_hash": split_hash,
            "ok": True,
            "batches": batch_rows,
        }
        write_json(dest / f"{dataset}_seed2026.json", summary)
        rows.append({"dataset": dataset, "ok": True, "path": str((dest / f"{dataset}_seed2026.json").relative_to(REPO))})
        print(f"frozen {dataset}: {len(batch_rows)} batches", flush=True)
    payload = {"rows": rows, "n_old_audit_batches_not_rerun": 320}
    write_json(dest / "summary.json", payload)
    return payload


def evaluate_gate(pilot_dir: Path) -> dict:
    lifts = {ds: [] for ds in DATASETS}
    for ds in DATASETS:
        for seed in DEV_SEEDS:
            pa = json.loads((pilot_dir / "A" / ds / f"seed_{seed}.json").read_text())
            ph = json.loads((pilot_dir / "H1" / ds / f"seed_{seed}.json").read_text())
            lifts[ds].append({
                "seed": seed,
                "A_val": pa["selected_val_acc"],
                "H1_val": ph["selected_val_acc"],
                "lift": ph["selected_val_acc"] - pa["selected_val_acc"],
            })
    per_task = {}
    pass_all = True
    for ds, items in lifts.items():
        mean = sum(x["lift"] for x in items) / len(items)
        signs = [1 if x["lift"] > 0 else (-1 if x["lift"] < 0 else 0) for x in items]
        same = signs[0] != 0 and all(s == signs[0] for s in signs)
        ok = mean >= GATE_MEAN and same
        per_task[ds] = {"mean_lift": mean, "same_sign": same, "ok": ok, "seeds": items}
        pass_all = pass_all and ok
    return {"passed": pass_all, "threshold": GATE_MEAN, "per_task": per_task}


def run_pilot(args) -> dict:
    saved = args.epochs, args.max_train
    args.epochs = PILOT_EPOCHS
    args.max_train = 60000
    n = 0
    for ds in DATASETS:
        for seed in DEV_SEEDS:
            for m in ("A", "H1"):
                run_one(m, ds, seed, args, "pilot")
                n += 1
    args.epochs, args.max_train = saved
    gate = evaluate_gate(OUT_ROOT / "pilot")
    write_json(OUT_ROOT / "pilot" / "gate.json", gate)
    print(f"S2 gate passed={gate['passed']}", flush=True)
    return {"runs": n, "gate": gate}


def run_smoke(args) -> dict:
    saved = args.epochs, args.max_train, args.max_test
    args.epochs = SMOKE_EPOCHS
    args.max_train = SMOKE_MAX_TRAIN
    args.max_test = 256
    n = 0
    for m in ("A", "H1"):
        run_one(m, "mnist", 2026, args, "smoke")
        n += 1
    args.epochs, args.max_train, args.max_test = saved
    return {"runs": n, "note": "not in main table"}


def evaluate_h2_gate(pilot_dir: Path) -> dict:
    """门槛在看结果前锁定：验证提升与成功对数配平。不触发 100 轮。"""
    lifts = {ds: [] for ds in DATASETS}
    for ds in DATASETS:
        for seed in DEV_SEEDS:
            pa = json.loads((pilot_dir / "A" / ds / f"seed_{seed}.json").read_text())
            ph = json.loads((pilot_dir / "H1" / ds / f"seed_{seed}.json").read_text())
            p2 = json.loads((pilot_dir / "H2" / ds / f"seed_{seed}.json").read_text())
            a_pairs = pa["stats"]["n_pairs_ok"]
            h2_pairs = p2["stats"]["n_pairs_ok"]
            ratio = (h2_pairs / a_pairs) if a_pairs else float("inf")
            lifts[ds].append({
                "seed": seed,
                "A_val": pa["selected_val_acc"],
                "H1_val": ph["selected_val_acc"],
                "H2_val": p2["selected_val_acc"],
                "lift_H2_A": p2["selected_val_acc"] - pa["selected_val_acc"],
                "lift_H2_H1": p2["selected_val_acc"] - ph["selected_val_acc"],
                "A_n_pairs_ok": a_pairs,
                "H2_n_pairs_ok": h2_pairs,
                "H1_final_update_l1": ph["stats"]["final_update_l1"],
                "H2_final_update_l1": p2["stats"]["final_update_l1"],
                "pair_ratio_H2_over_A": ratio,
                "pair_matched": PAIR_RATIO_LO <= ratio <= PAIR_RATIO_HI,
            })
    per_task = {}
    pass_all = True
    for ds, items in lifts.items():
        mean = sum(x["lift_H2_A"] for x in items) / len(items)
        signs = [1 if x["lift_H2_A"] > 0 else (-1 if x["lift_H2_A"] < 0 else 0) for x in items]
        same = signs[0] != 0 and all(s == signs[0] for s in signs)
        matched = all(x["pair_matched"] for x in items)
        ok = mean >= GATE_MEAN and same and matched
        per_task[ds] = {
            "mean_lift_H2_A": mean,
            "same_sign": same,
            "pair_matched": matched,
            "ok": ok,
            "seeds": items,
        }
        pass_all = pass_all and ok
    return {
        "passed": pass_all,
        "threshold": GATE_MEAN,
        "pair_ratio_window": [PAIR_RATIO_LO, PAIR_RATIO_HI],
        "per_task": per_task,
        "no_100_epoch": True,
    }


def run_h2_smoke(args) -> dict:
    saved = args.epochs, args.max_train, args.max_test
    args.epochs = SMOKE_EPOCHS
    args.max_train = SMOKE_MAX_TRAIN
    args.max_test = 256
    run_one("H2", "mnist", 2026, args, "smoke")
    args.epochs, args.max_train, args.max_test = saved
    return {"runs": 1, "note": "not in main table"}


def run_h2_pilot(args) -> dict:
    saved = args.epochs, args.max_train
    args.epochs = PILOT_EPOCHS
    args.max_train = 60000
    n = 0
    for ds in DATASETS:
        for seed in DEV_SEEDS:
            run_one("H2", ds, seed, args, "pilot")
            n += 1
    args.epochs, args.max_train = saved
    gate = evaluate_h2_gate(OUT_ROOT / "pilot")
    write_json(OUT_ROOT / "pilot" / "h2_gate.json", gate)
    print(f"H2 gate passed={gate['passed']} (no 100-epoch in this task)", flush=True)
    return {"runs": n, "gate": gate}


def _student_ci(diffs, t_crit: float = 2.776445):
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    std = var ** 0.5
    half = t_crit * std / (n ** 0.5)
    return {
        "n": n,
        "mean": mean,
        "sample_std": std,
        "ci95": [mean - half, mean + half],
        "advantage": (mean - half) > GATE_MEAN,
        "noninferior": (mean - half) > -GATE_MEAN,
    }


def _a_pairs_100(payload: dict) -> int:
    if "stats" in payload and "applied" in payload["stats"]:
        return int(payload["stats"]["applied"])
    return int(payload["stats"]["n_pairs_ok"])


def evaluate_h2_confirm() -> dict:
    v2 = V2_ROOT
    h1_dir = OUT_ROOT / "h1_confirm" / "H1"
    h2_dir = OUT_ROOT / "h2_confirm" / "H2"
    per_task = {}
    pass_all = True
    for ds in DATASETS:
        rows = []
        d_test_a, d_val_a, d_test_h1, ratios = [], [], [], []
        for seed in CONFIRM_SEEDS:
            pa = json.loads((v2 / "A" / ds / f"seed_{seed}.json").read_text())
            ph = json.loads((h1_dir / ds / f"seed_{seed}.json").read_text())
            p2 = json.loads((h2_dir / ds / f"seed_{seed}.json").read_text())
            a_pairs = _a_pairs_100(pa)
            h2_pairs = int(p2["stats"]["n_pairs_ok"])
            ratio = h2_pairs / a_pairs if a_pairs else float("inf")
            rec = {
                "seed": seed,
                "A_val": pa["selected_val_acc"],
                "A_test": pa["selected_test_acc"],
                "H1_val": ph["selected_val_acc"],
                "H1_test": ph["selected_test_acc"],
                "H2_val": p2["selected_val_acc"],
                "H2_test": p2["selected_test_acc"],
                "H2_best_epoch": p2["selected_epoch"],
                "A_n_pairs": a_pairs,
                "H2_n_pairs": h2_pairs,
                "pair_ratio_H2_over_A": ratio,
                "pair_matched": PAIR_RATIO_LO <= ratio <= PAIR_RATIO_HI,
                "H2_test_eval_calls": p2.get("call_counts", {}).get("test_eval_calls"),
                "feat_match_v2": p2.get("feature_vs_novelty_v2", {}).get("match"),
            }
            rows.append(rec)
            d_test_a.append(p2["selected_test_acc"] - pa["selected_test_acc"])
            d_val_a.append(p2["selected_val_acc"] - pa["selected_val_acc"])
            d_test_h1.append(p2["selected_test_acc"] - ph["selected_test_acc"])
            ratios.append(ratio)
        test_vs_a = _student_ci(d_test_a)
        val_vs_a = _student_ci(d_val_a)
        test_vs_h1 = _student_ci(d_test_h1)
        matched = all(r["pair_matched"] for r in rows)
        feat_ok = all(r["feat_match_v2"] for r in rows)
        calls_ok = all(r["H2_test_eval_calls"] == 1 for r in rows)
        task_pass = bool(
            matched and feat_ok and calls_ok
            and test_vs_a["noninferior"]
        )
        per_task[ds] = {
            "seeds": rows,
            "test_H2_minus_A": test_vs_a,
            "val_H2_minus_A": val_vs_a,
            "test_H2_minus_H1": test_vs_h1,
            "pair_matched": matched,
            "mean_pair_ratio": sum(ratios) / len(ratios),
            "ok_noninferior": task_pass,
            "ok_advantage": bool(matched and test_vs_a["advantage"]),
        }
        pass_all = pass_all and task_pass
    adv = [per_task[ds]["ok_advantage"] for ds in DATASETS]
    passed = bool(pass_all and any(adv))
    out = {
        "passed": passed,
        "both_tasks_noninferior": pass_all,
        "any_task_advantage": any(adv),
        "per_task": per_task,
        "replace_A": False,
        "rule": "locked in protocol_h2_confirm.json before runs",
    }
    write_json(OUT_ROOT / "h2_confirm" / "summary.json", out)
    return out


def run_h2_confirm(args) -> dict:
    saved = args.epochs, args.max_train
    args.epochs = CONFIRM_EPOCHS
    args.max_train = 60000
    n = 0
    for ds in DATASETS:
        for seed in CONFIRM_SEEDS:
            run_one("H2", ds, seed, args, "h2_confirm")
            n += 1
    args.epochs, args.max_train = saved
    summary = evaluate_h2_confirm()
    print(f"H2 confirm passed={summary['passed']} replace_A=False", flush=True)
    return {"runs": n, "summary": summary}


def run_confirm(args) -> dict:
    saved = args.epochs, args.max_train
    args.epochs = CONFIRM_EPOCHS
    args.max_train = 60000
    n = 0
    for ds in DATASETS:
        for seed in CONFIRM_SEEDS:
            run_one("H1", ds, seed, args, "h1_confirm")
            n += 1
    args.epochs, args.max_train = saved
    return {"runs": n}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="all",
                   choices=("checks", "frozen", "smoke", "pilot", "confirm", "all",
                            "h2-checks", "h2-smoke", "h2-pilot", "h2", "h2-confirm"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--margin", type=int, default=1)
    p.add_argument("--bound", type=int, default=1_000_000_000)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--force_confirm", action="store_true",
                   help="ignore S2 gate (not used by the default all path)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    mode = args.mode
    if mode in ("checks", "all"):
        run_checks(args)
    if mode in ("frozen", "all"):
        run_frozen(args)
    if mode in ("smoke", "all"):
        run_smoke(args)
    if mode in ("pilot", "all"):
        gate_pack = run_pilot(args)
        if mode == "all" and gate_pack["gate"]["passed"]:
            run_confirm(args)
        elif mode == "all":
            print("S2 gate failed or mixed; skipping 10x100 H1 confirm", flush=True)
    if mode == "confirm":
        run_confirm(args)
    if mode in ("h2-checks", "h2"):
        run_h2_checks()
    if mode in ("h2-smoke", "h2"):
        run_h2_smoke(args)
    if mode in ("h2-pilot", "h2"):
        run_h2_pilot(args)
    if mode == "h2-confirm":
        run_h2_confirm(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
