"""准确率 × 训练时间：现行 TC-CRP（A/H2/CUM）与可跑对照的统一入口。

产物只写 ``runs/publication_v24/compare_efficiency/``（Phase 1 起）。
Phase 0 产物仍在 ``runs/publication_v23/compare_efficiency/``，不覆盖。
不写 ``runs/compare/``、``novelty_v2/``、``publication_v22/``。
不调用 ``run_compare_baselines.run_tccrp``（旧隐藏层身份）。
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

import snn_cuda.experiments.run_publication_v22 as v22mod
from snn_cuda.experiments.bench_wallclock import timeit
from snn_cuda.experiments.run_publication_v22 import (
    CallCounter,
    acc_of,
    apply_A,
    apply_center_mode,
    apply_H2,
    cache_features,
    split_features,
    vote_batch,
)
from snn_cuda.experiments.run_publication_v23 import (
    train_vote,
    write_json,
)

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
CE_ROOT = ROOT / "runs" / "publication_v24" / "compare_efficiency"
DOCS = REPO / "docs" / "publication_v24" / "compare_efficiency"
V22_ROOT = ROOT / "runs" / "publication_v22"
V2_ROOT = ROOT / "runs" / "novelty_v2"
OLD_COMPARE = ROOT / "runs" / "compare"

ALLOWED_METRIC = (
    "unique_max_argmax",
    "strict_ttfs",
    "rate",
    "official_latency_csnn",
)
FORBIDDEN_TIME_KEYS = (
    "paper_train_seconds",
    "paper_elapsed",
    "reported_hours",
    "paper_gpu_hours",
    "paper_wallclock",
    "reported_train_time",
)
SAME_FEAT_METHODS = ("A", "H2", "CUM", "float_linear_free", "perceptron_multiclass")
TCCRP_METHODS = ("A", "H2", "CUM")
D_LR = 0.001
N_OUT = 10


def hardware_record(batch_size: int, precision: str) -> dict:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram = None
    if torch.cuda.is_available():
        vram = int(torch.cuda.get_device_properties(0).total_memory)
    return {
        "gpu": gpu,
        "vram_bytes": vram,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "batch_size": int(batch_size),
        "precision": precision,
        "note": "wall-clock fields in this JSON were measured on this device",
    }


def peak_memory_bytes() -> int:
    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def cache_features_ce(dataset, max_train, max_test, batch, device, t_feature):
    """复用 v22 的 cache_features，缓存写到本阶段目录。

    特征提取秒数记**首次编码**的墙钟，后续命中缓存时仍用该值，避免同特征家族里
    后跑的方法把编码代价藏进接近 0 的加载时间。
    """
    old = v22mod.OUT_ROOT
    v22mod.OUT_ROOT = CE_ROOT
    try:
        pack = cache_features(dataset, max_train, max_test, batch, device, t_feature)
    finally:
        v22mod.OUT_ROOT = old
    elapsed = float(sum(t_feature))
    side = CE_ROOT / "features" / f"{dataset}_n{int(max_train)}_encode_seconds.json"
    side.parent.mkdir(parents=True, exist_ok=True)
    if side.exists():
        enc = float(json.loads(side.read_text(encoding="utf-8"))["encode_seconds"])
    else:
        enc = elapsed
        write_json(side, {
            "dataset": dataset,
            "max_train": int(max_train),
            "encode_seconds": enc,
        })
    pack["encode_seconds"] = enc
    pack["feature_load_seconds"] = elapsed
    t_feature.clear()
    t_feature.append(enc)
    return pack


def skip_log_default() -> list:
    skipped = []
    dvs_flag = REPO / "docs" / "publication_v24" / "compare_efficiency" / "dvs_download.json"
    if dvs_flag.exists():
        try:
            info = json.loads(dvs_flag.read_text(encoding="utf-8"))
            if not info.get("ok"):
                skipped.append({
                    "method": "DVS128_Gesture",
                    "reason": info.get("reason", "download failed"),
                    "phase": 1,
                })
        except Exception:  # noqa: BLE001
            pass
    skipped.append({
        "method": "stidi_bp",
        "reason": "Phase 0 diagnose: MNIST val 0.101 vs paper 0.992; exclude from main table",
        "phase": 0,
    })
    return skipped


def _assert_ce_path(path: Path) -> None:
    path = path.resolve()
    root = CE_ROOT.resolve()
    if root not in path.parents and path != root:
        raise RuntimeError(f"refusing to write outside compare_efficiency: {path}")
    for banned in (OLD_COMPARE, V22_ROOT, V2_ROOT):
        b = banned.resolve()
        if b in path.parents or path == b:
            raise RuntimeError(f"refusing to write into frozen tree {banned}")


def out_json(protocol: str, method: str, dataset: str, seed: int,
             budget_minutes: int | None = None) -> Path:
    if protocol == "P2":
        p = CE_ROOT / "P2" / method / dataset / f"budget_{int(budget_minutes)}" / f"seed_{seed}.json"
    elif protocol == "smoke":
        p = CE_ROOT / "smoke" / method / dataset / f"seed_{seed}.json"
    else:
        p = CE_ROOT / protocol / method / dataset / f"seed_{seed}.json"
    _assert_ce_path(p)
    return p


def curve_path(protocol: str, method: str, dataset: str, seed: int) -> Path:
    p = CE_ROOT / "curves" / f"{protocol}_{method}_{dataset}_seed_{seed}.json"
    _assert_ce_path(p)
    return p


def _best_from_hist(hist: list) -> tuple[int, float, float]:
    best_ep, best_va, best_sec = 0, -1.0, 0.0
    for rec in hist:
        va = float(rec.get("val_acc", rec.get("train_acc", -1.0)))
        if va > best_va:
            best_va = va
            best_ep = int(rec["epoch"])
            best_sec = float(rec.get("wall_seconds_cum", rec.get("seconds", 0.0)))
    return best_ep, best_va, best_sec


def run_current_identity(method: str, dataset: str, seed: int, args,
                     protocol: str, wall_budget: float | None,
                     compute_test: bool) -> dict:
    if method not in TCCRP_METHODS:
        raise ValueError(method)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reset_peak()
    t0 = time.time()
    t_feat: list = []
    pack = cache_features_ce(dataset, args.max_train, args.max_test, args.batch, device, t_feat)
    feature_seconds = float(sum(t_feat))
    feature_load = float(pack.get("feature_load_seconds", feature_seconds))
    Xtr_r, ytr, Xva, yva, split_hash = split_features(
        pack["f_all"], pack["y_all"], args.val_frac, seed)
    Xtr, Xva, _ = apply_center_mode(Xtr_r, Xva, "none")
    Xtr = Xtr.to(device)
    Xva = Xva.to(device)
    ytr = ytr.to(device)
    yva = yva.to(device)
    counter = CallCounter()
    W, _mem, hist, stats = train_vote(
        method, Xtr, ytr, Xva, yva, args, seed, counter,
        max_wall_seconds=wall_budget)
    test_seconds = 0.0
    test_acc = None
    if compute_test:
        Xte, _, _ = apply_center_mode(pack["f_te"], pack["f_te"][:1], "none")
        t1 = time.time()
        test_acc = acc_of(Xte.to(device), pack["y_te"].to(device), W, counter, "test")
        test_seconds = time.time() - t1
    best_ep, best_va, best_sec = _best_from_hist(hist)
    n_ep = max(len(hist), 1)
    train_seconds = float(stats.get("seconds_train", 0.0))
    val_seconds = float(stats.get("seconds_validation", 0.0))
    e2e = time.time() - t0
    payload = {
        "method": method,
        "dataset": dataset,
        "seed": int(seed),
        "protocol": protocol,
        "metric_kind": "unique_max_argmax",
        "not_matched": False,
        "architecture": "single_layer_integer_linear",
        "n_params": int(W.numel()),
        "time_steps": 1,
        "feature_source": "raw_ttfs",
        "hidden": False,
        "decision": "unique_max_argmax",
        "feat_sha": pack["feat_sha"],
        "split_hash": split_hash,
        "hardware": hardware_record(args.batch, "int32_W+float64_score"),
        "feature_seconds": feature_seconds,
        "feature_load_seconds": feature_load,
        "train_seconds": train_seconds,
        "seconds_per_epoch": train_seconds / n_ep,
        "epochs_to_best_val": best_ep,
        "seconds_to_best_val": best_sec,
        "validation_seconds": val_seconds,
        "test_seconds": test_seconds,
        "process_seconds": e2e,
        "end_to_end_seconds": feature_seconds + train_seconds + val_seconds + test_seconds,
        "peak_memory_bytes": peak_memory_bytes(),
        "selected_val_acc": best_va,
        "selected_test_acc": test_acc,
        "call_counts": counter.as_dict(),
        "history": hist,
        "stats": stats,
        "identity": "publication_v23_train_vote",
    }
    return payload, [
        {
            "epoch": r["epoch"],
            "seconds": feature_seconds + float(r.get("wall_seconds_cum", 0.0)),
            "val_acc": r["val_acc"],
            "metric_kind": "unique_max_argmax",
        }
        for r in hist
    ], counter


def train_float_linear(method: str, Xtr, ytr, Xval, yval, args, order_seed: int,
                       counter: CallCounter, wall_budget: float | None):
    n_out, d = N_OUT, Xtr.shape[1]
    dev = Xtr.device
    hist, best = [], (-1.0, None, 0)
    t_train = t_val = 0.0
    t_origin = time.time()
    stopped = False
    perm_gen = torch.Generator(device="cpu")
    perm_gen.manual_seed(int(order_seed))
    if method == "float_linear_free":
        P = torch.zeros(n_out, d, dtype=torch.float64, device=dev, requires_grad=True)
        opt = torch.optim.SGD([P], lr=D_LR)

        def W_of():
            return P - P.mean(dim=1, keepdim=True)
    else:
        W = torch.zeros(n_out, d, dtype=torch.float64, device=dev)

        def W_of():
            return W

    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(Xtr.shape[0], generator=perm_gen).to(dev)
        t0 = time.time()
        if method == "float_linear_free":
            for i in range(0, Xtr.shape[0], args.batch):
                idx = perm[i:i + args.batch]
                Xb, yb = Xtr[idx].to(torch.float64), ytr[idx]
                Ww = W_of()
                S = Xb @ Ww.t()
                s_y = S.gather(1, yb.view(-1, 1)).squeeze(1)
                Sm = S.clone()
                Sm.scatter_(1, yb.view(-1, 1), float("-inf"))
                hinge = torch.relu((args.margin) + Sm.max(1).values - s_y).mean()
                opt.zero_grad()
                hinge.backward()
                opt.step()
        else:
            for i in range(0, Xtr.shape[0], args.batch):
                idx = perm[i:i + args.batch]
                V, nvi, nns, _, _ = vote_batch(Xtr[idx], ytr[idx], W, args.margin)
                if nns:
                    continue
                active = (V != 0).any(dim=1).nonzero(as_tuple=False).view(-1)
                for c in active.tolist():
                    W[c] = W[c] + V[c].to(torch.float64)
        t_train += time.time() - t0
        t1 = time.time()
        with torch.no_grad():
            Ww = W_of().detach() if method == "float_linear_free" else W
            va = acc_of(Xval, yval, Ww, counter, "val")
        t_val += time.time() - t1
        if va > best[0]:
            best = (va, Ww.detach().clone(), ep)
        rec = {
            "epoch": ep,
            "val_acc": va,
            "train_seconds": round(time.time() - t0, 4),
            "seconds_train_cum": round(t_train, 4),
            "seconds_val_cum": round(t_val, 4),
            "wall_seconds_cum": round(time.time() - t_origin, 4),
        }
        hist.append(rec)
        if wall_budget is not None and (time.time() - t_origin) >= float(wall_budget):
            rec["stopped_by_wallclock"] = True
            stopped = True
            break
    stats = {
        "best_epoch": best[2],
        "best_val": best[0],
        "seconds_train": round(t_train, 4),
        "seconds_validation": round(t_val, 4),
        "stopped_by_wallclock": stopped,
        "lr": D_LR if method == "float_linear_free" else None,
    }
    return best[1], hist, stats


def run_same_feature_ceiling(method: str, dataset: str, seed: int, args,
                             protocol: str, wall_budget: float | None,
                             compute_test: bool) -> tuple:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reset_peak()
    t0 = time.time()
    t_feat: list = []
    pack = cache_features_ce(dataset, args.max_train, args.max_test, args.batch, device, t_feat)
    feature_seconds = float(sum(t_feat))
    feature_load = float(pack.get("feature_load_seconds", feature_seconds))
    Xtr_r, ytr, Xva, yva, split_hash = split_features(
        pack["f_all"], pack["y_all"], args.val_frac, seed)
    Xtr, Xva, _ = apply_center_mode(Xtr_r, Xva, "none")
    Xtr, Xva = Xtr.to(device), Xva.to(device)
    ytr, yva = ytr.to(device), yva.to(device)
    counter = CallCounter()
    W, hist, stats = train_float_linear(
        method, Xtr, ytr, Xva, yva, args, seed, counter, wall_budget)
    test_seconds = 0.0
    test_acc = None
    if compute_test:
        Xte, _, _ = apply_center_mode(pack["f_te"], pack["f_te"][:1], "none")
        t1 = time.time()
        test_acc = acc_of(Xte.to(device), pack["y_te"].to(device), W, counter, "test")
        test_seconds = time.time() - t1
    best_ep, best_va, best_sec = _best_from_hist(hist)
    n_ep = max(len(hist), 1)
    train_seconds = float(stats["seconds_train"])
    payload = {
        "method": method,
        "dataset": dataset,
        "seed": int(seed),
        "protocol": protocol,
        "metric_kind": "unique_max_argmax",
        "not_matched": False,
        "architecture": "single_layer_float_linear",
        "n_params": int(W.numel()),
        "time_steps": 1,
        "role": "same_feature_ceiling",
        "feat_sha": pack["feat_sha"],
        "split_hash": split_hash,
        "hardware": hardware_record(args.batch, "float64"),
        "feature_seconds": feature_seconds,
        "feature_load_seconds": feature_load,
        "train_seconds": train_seconds,
        "seconds_per_epoch": train_seconds / n_ep,
        "epochs_to_best_val": best_ep,
        "seconds_to_best_val": best_sec,
        "validation_seconds": float(stats["seconds_validation"]),
        "test_seconds": test_seconds,
        "process_seconds": time.time() - t0,
        "end_to_end_seconds": feature_seconds + train_seconds + float(stats["seconds_validation"]) + test_seconds,
        "peak_memory_bytes": peak_memory_bytes(),
        "selected_val_acc": best_va,
        "selected_test_acc": test_acc,
        "call_counts": counter.as_dict(),
        "history": hist,
        "stats": stats,
    }
    curve = [
        {
            "epoch": r["epoch"],
            "seconds": feature_seconds + float(r.get("wall_seconds_cum", 0.0)),
            "val_acc": r["val_acc"],
            "metric_kind": "unique_max_argmax",
        }
        for r in hist
    ]
    return payload, curve, counter


def run_tet_ce(dataset: str, seed: int, args, protocol: str,
               wall_budget: float | None, compute_test: bool) -> tuple:
    from torch.utils.data import DataLoader, Subset

    from snn_cuda.baselines.tet_static import (
        StaticVGGSNN,
        TET_ROOT,
        _ensure_official,
        _eval,
        _prepare_datasets,
    )

    TET_loss, seed_all, _, _, _ = _ensure_official()
    if str(TET_ROOT) not in sys.path:
        sys.path.insert(0, str(TET_ROOT))

    device = args.device
    reset_peak()
    t0 = time.time()
    seed_all(seed)
    data_root = ROOT / "data"
    t_load0 = time.time()
    train_ds, test_ds, in_ch, size = _prepare_datasets(dataset, data_root, args.max_train)
    n_val = max(1, int(len(train_ds) * args.val_frac))
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(len(train_ds), generator=g)
    val_idx = perm[:n_val].tolist()
    tr_idx = perm[n_val:].tolist()
    train_loader = DataLoader(Subset(train_ds, tr_idx), batch_size=args.batch,
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(Subset(train_ds, val_idx), batch_size=args.batch,
                            shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False,
                             num_workers=0, pin_memory=True)
    feature_seconds = time.time() - t_load0
    model = StaticVGGSNN(in_ch, size, args.time_steps).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.tet_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    hist = []
    t_train = t_val = 0.0
    t_origin = time.time()
    best = (-1.0, None, 0)
    stopped = False
    for ep in range(1, args.epochs + 1):
        model.train()
        e0 = time.time()
        running = correct = total = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = TET_loss(outputs, labels, criterion, args.tet_means, args.tet_lamb)
            loss.mean().backward()
            optimizer.step()
            running += float(loss.mean().item())
            pred = outputs.mean(1).argmax(1)
            correct += int(pred.eq(labels).sum().item())
            total += int(labels.size(0))
        scheduler.step()
        t_train += time.time() - e0
        t1 = time.time()
        va = _eval(model, val_loader, device)
        t_val += time.time() - t1
        if va > best[0]:
            best = (va, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
        rec = {
            "epoch": ep,
            "train_acc": correct / max(total, 1),
            "val_acc": va,
            "loss": running,
            "train_seconds": round(time.time() - e0, 4),
            "seconds_train_cum": round(t_train, 4),
            "seconds_val_cum": round(t_val, 4),
            "wall_seconds_cum": round(time.time() - t_origin, 4),
        }
        hist.append(rec)
        print(f"  [tet] ep {ep}: val={va:.4f} ({rec['train_seconds']:.1f}s)", flush=True)
        if wall_budget is not None and (time.time() - t_origin) >= float(wall_budget):
            rec["stopped_by_wallclock"] = True
            stopped = True
            break
    test_seconds = 0.0
    test_acc = None
    if compute_test and best[1] is not None:
        model.load_state_dict(best[1])
        t2 = time.time()
        test_acc = _eval(model, test_loader, device)
        test_seconds = time.time() - t2
    best_ep, best_va, best_sec = _best_from_hist(hist)
    n_ep = max(len(hist), 1)
    n_params = int(sum(p.numel() for p in model.parameters()))
    payload = {
        "method": "tet",
        "dataset": dataset,
        "seed": int(seed),
        "protocol": protocol,
        "metric_kind": "rate",
        "not_matched": True,
        "architecture": "VGGSNN_static",
        "n_params": n_params,
        "time_steps": int(args.time_steps),
        "feat_sha": "not_applicable",
        "split_hash": "not_applicable",
        "hardware": hardware_record(args.batch, "fp32"),
        "feature_seconds": feature_seconds,
        "train_seconds": t_train,
        "seconds_per_epoch": t_train / n_ep,
        "epochs_to_best_val": best_ep,
        "seconds_to_best_val": best_sec,
        "validation_seconds": t_val,
        "test_seconds": test_seconds,
        "end_to_end_seconds": time.time() - t0,
        "peak_memory_bytes": peak_memory_bytes(),
        "selected_val_acc": best_va,
        "selected_test_acc": test_acc,
        "call_counts": {"val_acc_calls": len(hist), "test_eval_calls": int(bool(compute_test))},
        "history": hist,
        "stats": {"stopped_by_wallclock": stopped, "paper": "Deng et al., ICLR 2022"},
        "note": "rate-coded VGG-SNN; cross-metric vs TC-CRP; mark not_matched",
    }
    curve = [
        {
            "epoch": r["epoch"],
            "seconds": feature_seconds + float(r["wall_seconds_cum"]),
            "val_acc": r["val_acc"],
            "metric_kind": "rate",
        }
        for r in hist
    ]
    dummy = CallCounter()
    dummy.val_acc = len(hist)
    dummy.test_acc = int(bool(compute_test))
    return payload, curve, dummy


def run_ettfs_ce(dataset: str, seed: int, args, protocol: str,
                 wall_budget: float | None, compute_test: bool) -> tuple:
    from snn_cuda.baselines.ettfs_mnist import run_ettfs

    reset_peak()
    rec = run_ettfs(
        dataset=dataset,
        epochs=int(args.epochs),
        batch=int(args.batch),
        seed=int(seed),
        device=args.device,
        max_train=int(args.max_train) if int(args.max_train) < 60000 else None,
        max_wall_seconds=wall_budget,
        eval_test=bool(compute_test),
        val_frac=float(args.val_frac),
    )
    rec["protocol"] = protocol
    rec["hardware"] = hardware_record(args.batch, "fp32")
    if rec.get("peak_memory_bytes", 0) == 0:
        rec["peak_memory_bytes"] = peak_memory_bytes()
    curve = [
        {
            "epoch": r["epoch"],
            "seconds": rec["feature_seconds"] + float(r["wall_seconds_cum"]),
            "val_acc": r["val_acc"],
            "metric_kind": rec["metric_kind"],
        }
        for r in rec.get("history") or []
    ]
    dummy = CallCounter()
    dummy.val_acc = len(rec.get("history") or [])
    dummy.test_acc = int(bool(compute_test))
    return rec, curve, dummy


def save_run(payload: dict, curve: list, protocol: str, seed: int,
             budget_minutes: int | None = None) -> Path:
    path = out_json(protocol, payload["method"], payload["dataset"], seed, budget_minutes)
    write_json(path, payload)
    write_json(curve_path(protocol, payload["method"], payload["dataset"], seed), {
        "method": payload["method"],
        "dataset": payload["dataset"],
        "seed": seed,
        "protocol": protocol,
        "metric_kind": payload["metric_kind"],
        "not_matched": payload.get("not_matched", False),
        "architecture": payload.get("architecture"),
        "n_params": payload.get("n_params"),
        "time_steps": payload.get("time_steps"),
        "points": curve,
    })
    return path


def run_one(method: str, dataset: str, seed: int, args, protocol: str,
            wall_budget: float | None, compute_test: bool,
            budget_minutes: int | None = None) -> dict:
    if method in TCCRP_METHODS:
        payload, curve, counter = run_current_identity(
            method, dataset, seed, args, protocol, wall_budget, compute_test)
    elif method in ("float_linear_free", "perceptron_multiclass"):
        payload, curve, counter = run_same_feature_ceiling(
            method, dataset, seed, args, protocol, wall_budget, compute_test)
    elif method == "tet":
        payload, curve, counter = run_tet_ce(
            dataset, seed, args, protocol, wall_budget, compute_test)
    elif method == "ettfs":
        payload, curve, counter = run_ettfs_ce(
            dataset, seed, args, protocol, wall_budget, compute_test)
    else:
        raise ValueError(f"unsupported method {method}")
    path = save_run(payload, curve, protocol, seed, budget_minutes)
    payload["_path"] = str(path)
    payload["_counter"] = counter
    print(f"wrote {path} val={payload['selected_val_acc']:.4f} "
          f"e2e={payload['end_to_end_seconds']:.1f}s", flush=True)
    return payload


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def _check_tccrp_identity() -> dict:
    from snn_cuda.experiments.run_publication_v23 import apply_A as a23
    from snn_cuda.experiments.run_publication_v23 import apply_H2 as h23

    no_old = "snn_cuda.experiments.run_tccrp" not in sys.modules
    uses_v23 = train_vote.__module__.endswith("run_publication_v23")
    same_a = apply_A is a23
    d, k, bound = 16, 3, 1_000_000_000
    g = torch.Generator().manual_seed(2026)
    V = torch.randint(-20, 21, (2, d), generator=g, dtype=torch.int64)
    V[1] = 0
    Wa = torch.zeros(2, d, dtype=torch.int32)
    Wb = torch.zeros(2, d, dtype=torch.int32)
    apply_A(Wa, V, k, bound)
    a23(Wb, V, k, bound)
    num_ok = bool(torch.equal(Wa, Wb))
    device = "cpu"
    X = torch.randint(0, 200, (8, d), dtype=torch.int32)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.int64)
    args = argparse.Namespace(epochs=1, batch=8, pairs=k, margin=1, bound=bound)
    counter = CallCounter()
    Wtv, _, _, _ = train_vote("A", X.to(device), y, X.to(device), y, args, 2026, counter)
    perm_gen = torch.Generator(device="cpu")
    perm_gen.manual_seed(2026)
    perm = torch.randperm(X.shape[0], generator=perm_gen)
    Wman10 = torch.zeros(N_OUT, d, dtype=torch.int32)
    V10, _, nns10, _, _ = vote_batch(X[perm], y[perm], Wman10, 1)
    if not nns10:
        apply_A(Wman10, V10, k, bound)
    step_ok = bool(torch.equal(Wtv.cpu(), Wman10))
    names_ok = all(m in TCCRP_METHODS for m in ("A", "H2", "CUM"))
    return {
        "name": "tccrp_identity",
        "ok": bool(no_old and uses_v23 and same_a and num_ok and step_ok and names_ok and h23 is apply_H2),
        "no_old_tccrp_call": no_old,
        "train_vote_from_v23": uses_v23,
        "apply_A_is_v23": same_a,
        "one_step_A_match": num_ok,
        "train_vote_A_matches_apply_A": step_ok,
        "methods": list(TCCRP_METHODS),
    }


def _check_same_features(records: list) -> dict:
    groups = {}
    for rec in records:
        if rec.get("method") not in SAME_FEAT_METHODS:
            continue
        key = (rec["dataset"], rec.get("seed"), rec.get("protocol"))
        groups.setdefault(key, []).append(rec)
    mismatches = []
    compared = 0
    for key, recs in groups.items():
        if len(recs) < 2:
            continue
        compared += 1
        f0, s0 = recs[0]["feat_sha"], recs[0]["split_hash"]
        for r in recs[1:]:
            if r["feat_sha"] != f0 or r["split_hash"] != s0:
                mismatches.append({"key": list(key), "method": r["method"]})
    return {
        "name": "same_features",
        "ok": len(mismatches) == 0,
        "groups_compared": compared,
        "mismatches": mismatches,
        "scope": "A/H2/CUM/float_linear_free/perceptron_multiclass share feat_sha+split_hash",
    }


def _check_timing_complete(records: list) -> dict:
    need = (
        "hardware", "feature_seconds", "train_seconds", "end_to_end_seconds",
        "seconds_per_epoch", "epochs_to_best_val", "seconds_to_best_val",
        "validation_seconds", "test_seconds", "peak_memory_bytes",
    )
    missing = []
    for rec in records:
        miss = [k for k in need if k not in rec]
        if miss:
            missing.append({"method": rec.get("method"), "missing": miss})
    return {"name": "timing_complete", "ok": len(missing) == 0, "missing": missing}


def _check_no_reported_time(records: list) -> dict:
    hits = []
    for rec in records:
        for k in FORBIDDEN_TIME_KEYS:
            if k in rec:
                hits.append({"method": rec.get("method"), "key": k})
        blob = json.dumps(rec)
        for k in FORBIDDEN_TIME_KEYS:
            if k in blob:
                hits.append({"method": rec.get("method"), "key_in_nested": k})
    # unique
    uniq = [dict(t) for t in {tuple(sorted(h.items())) for h in hits}]
    return {"name": "no_reported_time", "ok": len(uniq) == 0, "hits": uniq}


def _check_metric_kind(records: list) -> dict:
    bad = []
    for rec in records:
        mk = rec.get("metric_kind")
        if mk not in ALLOWED_METRIC:
            bad.append({"method": rec.get("method"), "metric_kind": mk})
    return {"name": "metric_kind", "ok": len(bad) == 0, "bad": bad,
            "allowed": list(ALLOWED_METRIC)}


def _check_test_isolation(records: list, counters: list) -> dict:
    import inspect
    src = inspect.getsource(train_vote)
    sig_ok = "Xte" not in src and "y_te" not in src
    leaks = []
    for rec, ctr in zip(records, counters):
        n_test = rec.get("call_counts", {}).get("test_eval_calls", None)
        if ctr is not None:
            n_test = ctr.test_acc
        if rec.get("protocol") in ("smoke", "P1", "P2") and not rec.get("compute_test"):
            if n_test not in (0, None) and rec.get("selected_test_acc") is not None:
                if rec.get("protocol") == "smoke":
                    leaks.append({"method": rec.get("method"), "test_eval_calls": n_test})
        if rec.get("protocol") == "smoke" and rec.get("selected_test_acc") is not None:
            leaks.append({"method": rec.get("method"), "smoke_has_test_acc": True})
    return {
        "name": "test_isolation",
        "ok": bool(sig_ok) and len(leaks) == 0,
        "train_vote_no_test_args": sig_ok,
        "leaks": leaks,
    }


def _operator_timeit() -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        return {"name": "operator_timeit", "ok": True, "skipped": "no_cuda"}
    d, k, bound, bsz = 784, 128, 1_000_000_000, 128
    X = torch.randint(0, 200, (bsz, d), dtype=torch.int32, device=device)
    y = torch.randint(0, 10, (bsz,), device=device)
    W = torch.zeros(N_OUT, d, dtype=torch.int32, device=device)

    def step():
        V, _, nns, _, _ = vote_batch(X, y, W, 1)
        if not nns:
            apply_A(W, V, k, bound)

    ms = timeit(step, iters=20, warmup=5)
    return {
        "name": "operator_timeit",
        "ok": True,
        "median_ms_vote_plus_apply_A": ms,
        "note": "CUDA-event median; not a substitute for end_to_end_seconds",
        "identity": "current A (no hidden layer)",
    }


def run_checks(records: list | None = None, counters: list | None = None) -> dict:
    CE_ROOT.mkdir(parents=True, exist_ok=True)
    dest = CE_ROOT / "checks"
    dest.mkdir(parents=True, exist_ok=True)
    proto = DOCS / "protocol.md"
    if proto.exists():
        (CE_ROOT / "protocol.md.sha256.txt").write_text(
            __import__("hashlib").sha256(proto.read_bytes()).hexdigest() + "\n",
            encoding="utf-8")
    records = records or []
    counters = counters or []
    checks = [
        _check_tccrp_identity(),
        _operator_timeit(),
    ]
    if records:
        checks.extend([
            _check_same_features(records),
            _check_timing_complete(records),
            _check_no_reported_time(records),
            _check_metric_kind(records),
            _check_test_isolation(records, counters),
        ])
    all_ok = all(c.get("ok", False) for c in checks)
    payload = {"all_ok": all_ok, "checks": checks}
    write_json(dest / "summary.json", payload)
    for c in checks:
        write_json(dest / f"{c['name']}.json", c)
        print(f"check {c['name']}: {'PASS' if c['ok'] else 'FAIL'}", flush=True)
    write_json(CE_ROOT / "skip_log.json", {"skipped": skip_log_default()})
    return payload


def run_smoke(args) -> dict:
    a = argparse.Namespace(**vars(args))
    a.epochs = 2
    a.max_train = 200
    a.max_test = 200
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    records, counters = [], []
    for m in methods:
        rec = run_one(m, "mnist", 2026, a, "smoke", wall_budget=None, compute_test=False)
        records.append(rec)
        counters.append(rec.pop("_counter", None))
    chk = run_checks(records, counters)
    if not chk["all_ok"]:
        raise SystemExit("Phase 0 checks failed after smoke")
    return {"n_runs": len(records), "checks": chk}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="accuracy × wall-clock comparison (current TC-CRP identity)")
    p.add_argument("--mode", default="smoke", choices=("checks", "smoke", "P1", "P2"))
    p.add_argument("--methods", default="A,H2,CUM,float_linear_free,perceptron_multiclass,tet,ettfs")
    p.add_argument("--datasets", default="mnist,fmnist")
    p.add_argument("--seeds", default="2026,1,2")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--margin", type=int, default=1)
    p.add_argument("--bound", type=int, default=1_000_000_000)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--time_steps", type=int, default=6, help="TET time steps")
    p.add_argument("--tet_lr", type=float, default=0.001)
    p.add_argument("--tet_means", type=float, default=1.0)
    p.add_argument("--tet_lamb", type=float, default=1e-3)
    p.add_argument("--budget_minutes", type=int, default=60)
    p.add_argument("--skip_existing", action="store_true",
                   help="skip a run if its JSON already exists")
    p.add_argument("--i_accept_gpu_budget", action="store_true",
                   help="required for P1/P2; PLAN.md §10 GPU approval")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    CE_ROOT.mkdir(parents=True, exist_ok=True)
    (CE_ROOT / "curves").mkdir(parents=True, exist_ok=True)
    (CE_ROOT / "checks").mkdir(parents=True, exist_ok=True)
    if args.mode == "checks":
        chk = run_checks()
        if not chk["all_ok"]:
            return 1
        return 0
    if args.mode == "smoke":
        run_smoke(args)
        return 0
    if args.mode in ("P1", "P2") and not args.i_accept_gpu_budget:
        print("P1/P2 blocked: PLAN.md §10 GPU budget not accepted "
              "(pass --i_accept_gpu_budget after user approval)", flush=True)
        return 2
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    wall = None
    budget_minutes = None
    protocol = args.mode
    compute_test = False
    if args.mode == "P2":
        wall = float(args.budget_minutes) * 60.0
        budget_minutes = int(args.budget_minutes)
        seeds = [seeds[0]]
    records, counters = [], []
    for ds in datasets:
        for seed in seeds:
            for m in methods:
                dest = out_json(protocol, m, ds, seed, budget_minutes)
                if args.skip_existing and dest.exists():
                    print(f"skip existing {dest}", flush=True)
                    continue
                rec = run_one(m, ds, seed, args, protocol, wall, compute_test,
                              budget_minutes=budget_minutes)
                counters.append(rec.pop("_counter", None))
                records.append(rec)
    chk = run_checks(records, counters)
    if not chk["all_ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
