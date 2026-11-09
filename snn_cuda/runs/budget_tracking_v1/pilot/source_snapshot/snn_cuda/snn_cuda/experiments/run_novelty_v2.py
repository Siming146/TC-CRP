"""V2 R2 短周期对照：同 raw_ttfs、同唯一最大 argmax。

方法 A–F 与文献近邻 N1（Crammer–Singer 加性多类感知机步）。
产物只写 ``runs/novelty_v2/``，不覆盖 ``runs/gpt_plan/``。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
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
OUT_ROOT = ROOT / "runs" / "novelty_v2"
PROTOCOL_PATH = OUT_ROOT / "protocol.json"
MASTER_SEEDS = (2026, 1, 2, 3, 4)
METHODS = ("A", "B", "C", "D", "E", "F", "N1")
HERE_HASH_FILES = (
    Path(__file__),
    Path(__file__).resolve().parents[1] / "pairing.py",
    Path(__file__).resolve().parents[1] / "encoding.py",
    Path(__file__).resolve().parent / "conserved_ttfs.py",
)


def _git_dirty() -> str:
    try:
        r = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            return "not_a_git_repo"
        return "dirty" if r.stdout.strip() else "clean"
    except Exception:  # noqa: BLE001
        return "unknown"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def source_manifest() -> dict:
    return {str(p.relative_to(ROOT.parent) if False else p.name): file_sha256(p)
            for p in HERE_HASH_FILES}


def unique_argmax_acc(S: torch.Tensor, y: torch.Tensor) -> float:
    best = S.max(dim=1).values
    uniq = (S == best.unsqueeze(1)).sum(dim=1) == 1
    return float(((S.argmax(1) == y) & uniq).float().mean())


def scores_of(X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    return X.to(torch.float64) @ W.to(torch.float64).t()


def acc_of(X, y, W) -> float:
    return unique_argmax_acc(scores_of(X, W), y)


def split_features(f_all, y_all, val_frac, split_seed):
    nv = int(f_all.shape[0] * val_frac)
    g = torch.Generator().manual_seed(int(split_seed))
    pv = torch.randperm(f_all.shape[0], generator=g)
    vi, ti = pv[:nv], pv[nv:]
    return f_all[ti], y_all[ti], f_all[vi], y_all[vi], sha256_of_tensor(pv.to(torch.int64))


def _encode_loader(loader, limit, t_max=1024):
    """raw_ttfs 只需要量化延迟编码，不编译 CUDA 内核。"""
    fs, ys, seen = [], [], 0
    for counts, labels in loader:
        f = quantized_latency_first(counts, t_max, n_levels=256, bright_first=True)
        fs.append(f.to(torch.int32).cpu())
        ys.append(labels)
        seen += counts.shape[0]
        if seen >= limit:
            break
    return torch.cat(fs)[:limit], torch.cat(ys)[:limit]


def cache_features(dataset, max_train, max_test, batch, split_seed, device):
    key = f"{dataset}_n{max_train}"
    path = OUT_ROOT / "features" / f"{key}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            pack = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            pack = torch.load(path, map_location="cpu")
        return pack
    loaders = make_image_loaders(dataset, batch_size=batch, v_max=255,
                                 max_train=max_train, seed=1701)
    f_all, y_all = _encode_loader(loaders["train"], max_train)
    f_te, y_te = _encode_loader(loaders["test"], max_test)
    pack = {"f_all": f_all, "y_all": y_all, "f_te": f_te, "y_te": y_te,
            "feat_sha": sha256_of_tensor(f_all), "device_note": device}
    torch.save(pack, path)
    return pack


def vote_batch(Xb, yb, W, margin):
    """与 conserved_ttfs.train_reader 相同的 batch 投票。"""
    n_out, d = W.shape
    S = scores_of(Xb, W)
    s_y = S.gather(1, yb.view(-1, 1)).squeeze(1)
    Sm = S.clone()
    Sm.scatter_(1, yb.view(-1, 1), float("-inf"))
    rival, yhat = Sm.max(1)
    bad = s_y <= rival + (margin - 1)
    V = torch.zeros(n_out, d, dtype=torch.int64, device=Xb.device)
    if not bool(bad.any()):
        return V, 0, 1
    qv = Xb[bad].to(torch.int64)
    V.index_add_(0, yb[bad], qv)
    V.index_add_(0, yhat[bad], -qv)
    return V, int(bad.sum()), 0


def independent_pm(v, k):
    """B：正票 top-k 做 +1，负票 top-k 做 −1，不配平。"""
    if not bool(v.any()):
        z = v.new_zeros((0,), dtype=torch.long)
        return z, z
    order = torch.argsort(v, descending=True, stable=True)
    pos = order[v[order] > 0][:k]
    rev = torch.flip(order, dims=[0])
    neg = rev[v[rev] < 0][:k]
    return pos, neg


def random_pairs(d, k, gen):
    k = min(k, d // 2)
    perm = torch.randperm(d, generator=gen)
    return perm[:k], perm[k:2 * k]


def train_vote_methods(method, Xtr, ytr, Xval, yval, args, order_seed):
    n_out, d = 10, Xtr.shape[1]
    dev = Xtr.device
    use_float = method in ("C", "N1")
    W = torch.zeros(n_out, d, dtype=torch.float64 if use_float else torch.int32, device=dev)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(order_seed))
    perm_gen = torch.Generator(device="cpu")
    perm_gen.manual_seed(int(order_seed))
    k = args.pairs
    margin = args.margin
    hist, best = [], (-1.0, None, 0)
    applied_tot = l1_tot = 0
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(Xtr.shape[0], generator=perm_gen).to(dev)
        ap = l1 = ns = vi = 0
        t0 = time.time()
        rowsums = []
        for i in range(0, Xtr.shape[0], args.batch):
            idx = perm[i:i + args.batch]
            V, nvi, nns = vote_batch(Xtr[idx], ytr[idx], W, margin)
            ns += nns
            vi += nvi
            if nns:
                continue
            active = (V != 0).any(dim=1).nonzero(as_tuple=False).view(-1).tolist()
            for c in active:
                v = V[c]
                if method == "A":
                    plus, minus = topk_pairs(v, W[c].to(torch.int32), args.bound, k)
                    plus, minus = plus.to(W.device), minus.to(W.device)
                    n_ok = apply_pairs(W[c], plus, minus, args.bound)
                    ap += n_ok
                    l1 += 2 * n_ok
                elif method == "B":
                    plus, minus = independent_pm(v, k)
                    if plus.numel():
                        W[c, plus] = W[c, plus] + 1
                    if minus.numel():
                        W[c, minus] = W[c, minus] - 1
                    n_ok = int(plus.numel() + minus.numel())
                    ap += n_ok
                    l1 += n_ok
                elif method == "C":
                    plus, minus = independent_pm(v, k)
                    if plus.numel():
                        W[c, plus] = W[c, plus] + 1.0
                    if minus.numel():
                        W[c, minus] = W[c, minus] - 1.0
                    W[c] = W[c] - W[c].mean()
                    n_ok = int(plus.numel() + minus.numel())
                    ap += n_ok
                    l1 += n_ok
                elif method == "F":
                    plus, minus = random_pairs(d, k, gen)
                    plus, minus = plus.to(W.device), minus.to(W.device)
                    n_ok = apply_pairs(W[c], plus, minus, args.bound)
                    ap += n_ok
                    l1 += 2 * n_ok
                elif method == "N1":
                    W[c] = W[c] + v.to(torch.float64)
                    ap += int((v != 0).sum())
                    l1 += int(v.abs().sum())
        va = acc_of(Xval, yval, W)
        rs = int(W.to(torch.float64).sum(1).abs().max().item()) if method != "C" else float(
            W.sum(1).abs().max().item())
        if va > best[0]:
            best = (va, W.clone(), ep)
        hist.append({"epoch": ep, "val_acc": va, "applied": ap, "l1": l1,
                     "no_signal_batches": ns, "violations": vi,
                     "rowsum_max_abs": rs, "seconds": round(time.time() - t0, 2)})
        applied_tot += ap
        l1_tot += l1
        print(f"  [{method}] 轮 {ep:>3}: val={va:.4f} 搬动={ap} L1={l1} 行和={rs} "
              f"({time.time()-t0:.1f}s)", flush=True)
    return best[1], hist, {"best_epoch": best[2], "best_val": best[0],
                           "applied": applied_tot, "l1": l1_tot}


def train_sgd(method, Xtr, ytr, Xval, yval, args, lr):
    n_out, d = 10, Xtr.shape[1]
    V = torch.zeros(n_out, d, dtype=torch.float64, device=Xtr.device, requires_grad=True)
    opt = torch.optim.SGD([V], lr=lr)
    hist, best = [], (-1.0, None, 0)
    perm_gen = torch.Generator(device="cpu")
    perm_gen.manual_seed(int(args.order_seed))

    def W_of(P):
        if method == "D":
            return P - P.mean(dim=1, keepdim=True)
        return P

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        perm = torch.randperm(Xtr.shape[0], generator=perm_gen).to(Xtr.device)
        loss_sum = 0.0
        n_b = 0
        for i in range(0, Xtr.shape[0], args.batch):
            idx = perm[i:i + args.batch]
            Xb, yb = Xtr[idx].to(torch.float64), ytr[idx]
            W = W_of(V)
            S = Xb @ W.t()
            s_y = S.gather(1, yb.view(-1, 1)).squeeze(1)
            Sm = S.clone()
            Sm.scatter_(1, yb.view(-1, 1), float("-inf"))
            hinge = torch.relu((args.margin) + Sm.max(1).values - s_y).mean()
            opt.zero_grad()
            hinge.backward()
            opt.step()
            loss_sum += float(hinge.detach())
            n_b += 1
        with torch.no_grad():
            W = W_of(V.detach())
            va = acc_of(Xval, yval, W)
            rs = float(W.sum(1).abs().max())
        if va > best[0]:
            best = (va, W.clone(), ep)
        hist.append({"epoch": ep, "val_acc": va, "hinge": loss_sum / max(n_b, 1),
                     "rowsum_max_abs": rs, "seconds": round(time.time() - t0, 2)})
        print(f"  [{method}] 轮 {ep:>3}: val={va:.4f} hinge={loss_sum/max(n_b,1):.4f} "
              f"行和={rs:.3e} ({time.time()-t0:.1f}s)", flush=True)
    return best[1], hist, {"best_epoch": best[2], "best_val": best[0], "lr": lr}


def common_mode_probe(X, W, cs=(1.0, 10.0, 100.0)):
    """R3：公共偏移、半通道偏移、单通道非公共扰动、破坏一行零和的负对照。"""
    Xf = X.to(torch.float64)
    S0 = scores_of(Xf, W)
    out = {}
    for c in cs:
        S = scores_of(Xf + c, W)
        out[str(c)] = float((S - S0).abs().max())
    d = Xf.shape[1]
    half = Xf.clone()
    half[:, : d // 2] = half[:, : d // 2] + 10.0
    out["partial_half_c10"] = float((scores_of(half, W) - S0).abs().max())
    one = Xf.clone()
    one[:, 0] = one[:, 0] + 10.0
    out["single_channel_c10"] = float((scores_of(one, W) - S0).abs().max())
    Wbad = W.to(torch.float64).clone()
    Wbad[0, 0] = Wbad[0, 0] + 1
    S_b = scores_of(Xf + 10.0, Wbad)
    S_b0 = scores_of(Xf, Wbad)
    out["neg_control_break_row0_c10"] = float((S_b - S_b0).abs().max())
    out["rowsum_max_abs"] = float(W.to(torch.float64).sum(1).abs().max())
    return out


def write_run(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_one(method, dataset, seed, args, lr_lock):
    out = OUT_ROOT / method / dataset / f"seed_{seed}.json"
    if out.exists() and not args.overwrite:
        print(f"skip existing {out}")
        return json.loads(out.read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pack = cache_features(dataset, args.max_train, args.max_test, args.batch, seed, device)
    Xtr_r, ytr, Xva_r, yva, split_hash = split_features(
        pack["f_all"], pack["y_all"], args.val_frac, seed)
    Xtr, Xva, m = apply_center_mode(Xtr_r, Xva_r, "none")
    Xtr, Xva = Xtr.to(device), Xva.to(device)
    ytr, yva = ytr.to(device), yva.to(device)
    t0 = time.time()
    args.order_seed = seed
    if method in ("A", "B", "C", "F", "N1"):
        W, hist, stats = train_vote_methods(method, Xtr, ytr, Xva, yva, args, seed)
    else:
        W, hist, stats = train_sgd(method, Xtr, ytr, Xva, yva, args, lr_lock)
    _, Xte, _ = apply_center_mode(Xtr_r, pack["f_te"], "none")
    Xte = Xte.to(device)
    yte = pack["y_te"].to(device)
    test_acc = acc_of(Xte, yte, W)
    pred = scores_of(Xte, W).argmax(1)
    probe = common_mode_probe(Xte[:512], W)
    payload = {
        "plan_version": "gpt_plan.md-2026-09-15-V2",
        "method": method, "dataset": dataset, "seed": seed,
        "protocol": json.loads(PROTOCOL_PATH.read_text()),
        "n_train": int(Xtr.shape[0]), "n_val": int(Xva.shape[0]), "n_test": int(Xte.shape[0]),
        "split_hash": split_hash, "feat_sha": pack["feat_sha"],
        "center_mode": "none", "test_eval_calls": 1,
        "selected_epoch": stats.get("best_epoch"), "selected_val_acc": stats.get("best_val"),
        "selected_test_acc": test_acc,
        "rowsum_max_abs": probe["rowsum_max_abs"],
        "common_mode": probe,
        "history": hist,
        "stats": {k: v for k, v in stats.items() if k != "best_val"},
        "git_commit": git_commit(),
        "git_dirty": _git_dirty(),
        "source_sha256": source_manifest(),
        "env": {"python": sys.version.split()[0], "torch": torch.__version__,
                "platform": platform.platform(),
                "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "best_weight_sha256": sha256_of_tensor(W.detach().to(torch.float64)),
        "test_pred_sha256": sha256_of_tensor(pred.to(torch.int64)),
        "train_seconds": round(time.time() - t0, 2),
    }
    write_run(out, payload)
    wt = OUT_ROOT / method / dataset / f"seed_{seed}_W.pt"
    torch.save(W.detach().cpu(), wt)
    print(f"wrote {out} test={test_acc:.4f}")
    return payload


def select_lr(args):
    # 短周期排错不得把 lr 锁写进全量协议产物。
    if int(args.max_train) < 60000:
        print("debug budget: skip D/E lr search, use 0.01", flush=True)
        return 0.01
    lock_path = OUT_ROOT / "lr_lock.json"
    if lock_path.exists() and not args.overwrite:
        return json.loads(lock_path.read_text())["lr"]
    print("=== D/E lr search on MNIST seed 2026 val ===", flush=True)
    best = (-1.0, 0.01)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pack = cache_features("mnist", args.max_train, args.max_test, args.batch, 2026, device)
    Xtr_r, ytr, Xva_r, yva, _ = split_features(pack["f_all"], pack["y_all"], args.val_frac, 2026)
    Xtr, Xva, _ = apply_center_mode(Xtr_r, Xva_r, "none")
    Xtr, Xva = Xtr.to(device), Xva.to(device)
    ytr, yva = ytr.to(device), yva.to(device)
    search_epochs = min(30, args.epochs)
    saved_ep = args.epochs
    args.epochs = search_epochs
    args.order_seed = 2026
    for lr in (0.01, 0.001):
        W, hist, stats = train_sgd("D", Xtr, ytr, Xva, yva, args, lr)
        va = stats["best_val"]
        print(f"  lr={lr} best_val={va:.4f}")
        if va > best[0]:
            best = (va, lr)
    args.epochs = saved_ep
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps({"lr": best[1], "val": best[0], "epochs_searched": search_epochs}) + "\n")
    return best[1]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--methods", default="A,B,C,D,E,F,N1")
    p.add_argument("--datasets", default="mnist,fmnist")
    p.add_argument("--seeds", default="2026,1,2,3,4")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--margin", type=int, default=1)
    p.add_argument("--bound", type=int, default=1_000_000_000)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    lr = None
    if any(m in methods for m in ("D", "E")):
        lr = select_lr(args)
        print(f"locked lr={lr}")
    for ds in datasets:
        for seed in seeds:
            for m in methods:
                run_one(m, ds, seed, args, lr if lr is not None else 0.01)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
