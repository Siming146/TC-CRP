"""调用官方 ETTFS MNIST 模型（Che et al., ICML 2026）做本地计时训练。

不经过其 ``main.py``（避免 wandb）。超参默认取 ``Code/MNIST/config/MNIST_baseline_ours.yml``。
产物路径由调用方指定，不得写入 ``runs/compare/``。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

REPO = Path(__file__).resolve().parents[3]
ETTFS_MNIST = REPO / "third_party" / "ETTFS" / "Code" / "MNIST"


def seed_all(seed: int) -> None:
    import os
    import random
    import numpy as np
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_official_modules():
    sj = REPO / "third_party" / "spikingjelly"
    drop = [p for p in sys.path if "temporal_efficient_training" in p]
    for p in drop:
        sys.path.remove(p)
    for p in (str(sj), str(ETTFS_MNIST)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    for key in list(sys.modules):
        mod = sys.modules.get(key)
        path = getattr(mod, "__file__", "") or ""
        if "temporal_efficient_training" in path.replace("\\", "/"):
            del sys.modules[key]
            continue
        if key in ("models", "neurons", "utils", "my_functional", "trainer"):
            if "ETTFS" not in path.replace("\\", "/"):
                del sys.modules[key]
    from spikingjelly.activation_based import neuron as sj_neuron
    if not hasattr(sj_neuron, "SimpleIFNode"):
        sj_neuron.SimpleIFNode = sj_neuron.IFNode
    from models import SpikeModel  # type: ignore
    from utils import MSELoss  # type: ignore
    return SpikeModel, MSELoss


def _args_from_yaml(dataset: str, epochs: int, batch: int, seed: int, device: str):
    import yaml

    cfg_path = ETTFS_MNIST / "config" / "MNIST_baseline_ours.yml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ns = argparse.Namespace(**{k: v for k, v in raw.items() if k is not None})
    ns.dataset = "MNIST" if dataset == "mnist" else "FashionMNIST"
    ns.epochs = int(epochs)
    ns.b = int(batch)
    ns.seed = int(seed)
    ns.device = device
    ns.j = 0
    ns.amp = False
    ns.debug = True
    ns.save_weight = False
    ns.out_dir = "/tmp/ettfs_unused"
    ns.data_dir = str(REPO / "snn_cuda" / "data")
    if not hasattr(ns, "use_affine"):
        ns.use_affine = 0
    if not hasattr(ns, "training_norm"):
        ns.training_norm = 1
    if not hasattr(ns, "v_th_trainable"):
        ns.v_th_trainable = 1
    if not hasattr(ns, "pooling"):
        ns.pooling = "avg"
    if not hasattr(ns, "smooth_onehot"):
        ns.smooth_onehot = 0
    return ns


def _eval(model, loader, device, loss_fn) -> float:
    model.eval()
    model.set_use_last_fire(0)
    correct = total = 0
    with torch.no_grad():
        for img, label in loader:
            img = img.to(device)
            label = label.to(device)
            out = model(img)
            model.reset_model()
            pred = out.argmax(1)
            correct += int(pred.eq(label).sum().item())
            total += int(label.numel())
    return correct / max(total, 1)


def run_ettfs(dataset: str, epochs: int, batch: int, seed: int, device: str,
              max_train: int | None, max_wall_seconds: float | None,
              eval_test: bool, val_frac: float = 0.1) -> dict:
    SpikeModel, MSELoss = _load_official_modules()
    seed_all(seed)
    args = _args_from_yaml(dataset, epochs, batch, seed, device)
    t0 = time.time()
    name = "MNIST" if dataset == "mnist" else "FashionMNIST"
    cls = getattr(datasets, name)
    mean_std = ((0.1307,), (0.3081,)) if dataset == "mnist" else ((0.2860,), (0.3530,))
    tf = [transforms.ToTensor()]
    if int(getattr(args, "trans_norm", 0)):
        tf.append(transforms.Normalize(*mean_std))
    transform = transforms.Compose(tf)
    data_root = Path(args.data_dir)
    train_ds = cls(str(data_root), True, transform=transform, download=True)
    test_ds = cls(str(data_root), False, transform=transform, download=True)
    if max_train is not None and int(max_train) < len(train_ds):
        g = torch.Generator().manual_seed(2026)
        idx = torch.randperm(len(train_ds), generator=g)[: int(max_train)].tolist()
        train_ds = Subset(train_ds, idx)
    n_val = max(1, int(len(train_ds) * val_frac))
    g2 = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(len(train_ds), generator=g2)
    val_idx, tr_idx = perm[:n_val].tolist(), perm[n_val:].tolist()
    feature_seconds = time.time() - t0
    train_loader = DataLoader(Subset(train_ds, tr_idx), batch_size=batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(train_ds, val_idx), batch_size=batch, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch, shuffle=False, num_workers=0)

    model = SpikeModel(args=args).to(device)
    model.setup_model()
    opt = torch.optim.SGD(model.parameters(), lr=float(args.lr), momentum=float(args.momentum),
                          weight_decay=float(args.weight_decay))
    loss_fn = MSELoss(args) if args.loss_fun == "mse" else torch.nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 1))
    hist = []
    t_train = t_val = 0.0
    t_origin = time.time()
    best = (-1.0, None, 0)
    stopped = False
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, epochs + 1):
        model.train()
        model.set_use_last_fire(int(getattr(args, "use_last_fire", 0)))
        e0 = time.time()
        running = correct = total = 0
        for img, label in train_loader:
            opt.zero_grad()
            img = img.to(device)
            label = label.to(device)
            out = model(img)
            loss = loss_fn(out, label)
            loss.backward()
            opt.step()
            model.reset_model()
            running += float(loss.item()) * int(label.numel())
            correct += int(out.argmax(1).eq(label).sum().item())
            total += int(label.numel())
        sched.step()
        t_train += time.time() - e0
        t1 = time.time()
        va = _eval(model, val_loader, device, loss_fn)
        t_val += time.time() - t1
        if va > best[0]:
            best = (va, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
        rec = {
            "epoch": ep,
            "train_acc": correct / max(total, 1),
            "val_acc": va,
            "loss": running / max(total, 1),
            "train_seconds": round(time.time() - e0, 4),
            "seconds_train_cum": round(t_train, 4),
            "seconds_val_cum": round(t_val, 4),
            "wall_seconds_cum": round(time.time() - t_origin, 4),
        }
        hist.append(rec)
        print(f"  [ettfs] ep {ep}: val={va:.4f} ({rec['train_seconds']:.1f}s)", flush=True)
        if max_wall_seconds is not None and (time.time() - t_origin) >= float(max_wall_seconds):
            rec["stopped_by_wallclock"] = True
            stopped = True
            break
    test_seconds = 0.0
    test_acc = None
    if eval_test and best[1] is not None:
        model.load_state_dict(best[1])
        t2 = time.time()
        test_acc = _eval(model, test_loader, device, loss_fn)
        test_seconds = time.time() - t2
    n_params = int(sum(p.numel() for p in model.parameters()))
    peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    n_ep = max(len(hist), 1)
    best_ep = best[2]
    best_sec = next((h["wall_seconds_cum"] for h in hist if h["epoch"] == best_ep), 0.0)
    return {
        "method": "ettfs",
        "dataset": dataset,
        "seed": int(seed),
        "metric_kind": "strict_ttfs",
        "not_matched": True,
        "decoder": "temporal_decoding",
        "architecture": "ettfs_784_256_10",
        "n_params": n_params,
        "time_steps": int(args.T),
        "feat_sha": "not_applicable",
        "split_hash": "not_applicable",
        "feature_seconds": feature_seconds,
        "train_seconds": t_train,
        "seconds_per_epoch": t_train / n_ep,
        "epochs_to_best_val": best_ep,
        "seconds_to_best_val": best_sec,
        "validation_seconds": t_val,
        "test_seconds": test_seconds,
        "end_to_end_seconds": time.time() - t0,
        "peak_memory_bytes": peak,
        "selected_val_acc": best[0],
        "selected_test_acc": test_acc,
        "history": hist,
        "stats": {"stopped_by_wallclock": stopped, "paper": "Che et al., ICML 2026"},
        "call_counts": {"val_acc_calls": len(hist), "test_eval_calls": int(bool(eval_test))},
        "note": "official ETTFS TTFS-IF + temporal decoding; not unique-max argmax",
    }
