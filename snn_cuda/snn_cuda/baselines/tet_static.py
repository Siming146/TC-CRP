"""用官方 TET 损失与 LIF 层，在静态图像上做全量训练。

官方仓库 ``third_party/temporal_efficient_training`` 的主脚本面向 CIFAR10-DVS。
论文同时报告了静态 CIFAR-10。这里复用官方 ``TET_loss`` 与 ``Layer`` / ``LIFSpike``，
把静态图按官方 ``add_dimention`` 沿时间维重复后训练。MNIST / Fashion-MNIST
按同一损失与流程补跑（原文主表没有这两项）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

REPO = Path(__file__).resolve().parents[3]
TET_ROOT = REPO / "third_party" / "temporal_efficient_training"

TET_loss = None
seed_all = None
Layer = None
SeqToANNContainer = None
add_dimention = None


def _ensure_official():
    """Load official TET modules after dropping a same-process ETTFS ``models`` cache."""
    global TET_loss, seed_all, Layer, SeqToANNContainer, add_dimention
    drop = [p for p in sys.path if "ETTFS" in p.replace("\\", "/")]
    for p in drop:
        sys.path.remove(p)
    if str(TET_ROOT) in sys.path:
        sys.path.remove(str(TET_ROOT))
    sys.path.insert(0, str(TET_ROOT))
    for key in list(sys.modules):
        mod = sys.modules.get(key)
        path = (getattr(mod, "__file__", "") or "").replace("\\", "/")
        if "ETTFS" in path:
            del sys.modules[key]
            continue
        if key == "models" or key.startswith("models.") or key in (
            "neurons", "utils", "my_functional", "trainer", "functions",
        ):
            if "temporal_efficient_training" not in path:
                del sys.modules[key]
    from functions import TET_loss as _tet_loss, seed_all as _seed_all  # type: ignore
    from models.layers import (  # type: ignore
        Layer as _Layer,
        SeqToANNContainer as _Seq,
        add_dimention as _add_dim,
    )
    TET_loss, seed_all = _tet_loss, _seed_all
    Layer, SeqToANNContainer, add_dimention = _Layer, _Seq, _add_dim
    return TET_loss, seed_all, Layer, SeqToANNContainer, add_dimention


_ensure_official()


class StaticVGGSNN(nn.Module):
    """官方 VGGSNN 的静态图版本：输入通道 1 或 3，空间 28 或 32。"""

    def __init__(self, in_ch: int, img_size: int, time_steps: int, n_class: int = 10):
        super().__init__()
        self.time_steps = time_steps
        pool = SeqToANNContainer(nn.AvgPool2d(2))
        self.features = nn.Sequential(
            Layer(in_ch, 64, 3, 1, 1),
            Layer(64, 128, 3, 1, 1),
            pool,
            Layer(128, 256, 3, 1, 1),
            Layer(256, 256, 3, 1, 1),
            pool,
            Layer(256, 512, 3, 1, 1),
            Layer(512, 512, 3, 1, 1),
            pool,
        )
        spatial = img_size // 8
        self.classifier = SeqToANNContainer(nn.Linear(512 * spatial * spatial, n_class))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = add_dimention(x.clone(), self.time_steps)
        x = self.features(x)
        x = torch.flatten(x, 2)
        return self.classifier(x)


def _prepare_datasets(dataset: str, data_root: Path, max_train: int | None = None):
    if dataset == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        train = datasets.CIFAR10(str(data_root), True, transform=train_tf, download=True)
        test = datasets.CIFAR10(str(data_root), False, transform=test_tf, download=True)
        in_ch, size = 3, 32
    else:
        name = "MNIST" if dataset == "mnist" else "FashionMNIST"
        cls = getattr(datasets, name)
        train_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
        test_tf = train_tf
        train = cls(str(data_root), True, transform=train_tf, download=True)
        test = cls(str(data_root), False, transform=test_tf, download=True)
        in_ch, size = 1, 28
    if max_train is not None and int(max_train) < len(train):
        g = torch.Generator().manual_seed(2026)
        idx = torch.randperm(len(train), generator=g)[: int(max_train)].tolist()
        train = Subset(train, idx)
    return train, test, in_ch, size


def _loaders(dataset: str, batch: int, data_root: Path, max_train: int | None = None):
    train, test, in_ch, size = _prepare_datasets(dataset, data_root, max_train)
    return (
        DataLoader(train, batch_size=batch, shuffle=True, num_workers=2, pin_memory=True),
        DataLoader(test, batch_size=batch, shuffle=False, num_workers=2, pin_memory=True),
        in_ch, size,
    )


@torch.no_grad()
def _eval(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images = images.to(device)
        out = model(images).mean(1)
        pred = out.argmax(1).cpu()
        correct += int(pred.eq(labels).sum().item())
        total += int(labels.size(0))
    return correct / max(total, 1)


def run_tet(dataset: str, epochs: int, batch: int, seed: int, time_steps: int,
            lr: float, means: float, lamb: float, out_path: Path, device: str,
            data_root: Path, max_train: int | None = None,
            max_wall_seconds: float | None = None, eval_test: bool = True) -> dict:
    seed_all(seed)
    train_loader, test_loader, in_ch, size = _loaders(dataset, batch, data_root, max_train)
    model = StaticVGGSNN(in_ch, size, time_steps).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = []
    t0 = time.time()
    best = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        e0 = time.time()
        running = correct = total = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = TET_loss(outputs, labels, criterion, means, lamb)
            loss.mean().backward()
            optimizer.step()
            running += float(loss.mean().item())
            pred = outputs.mean(1).argmax(1)
            correct += int(pred.eq(labels).sum().item())
            total += int(labels.size(0))
        scheduler.step()
        train_acc = correct / max(total, 1)
        # 验证从训练集切一小段不合适；按原文在每个 epoch 看 test 仅用于日志，
        # 最终报告仍只取训练结束后的一次完整测试。
        rec = {"epoch": epoch, "train_acc": train_acc, "loss": running,
               "seconds": time.time() - e0,
               "wall_seconds_cum": time.time() - t0}
        history.append(rec)
        print(f"[TET {dataset} {epoch}/{epochs}] train={train_acc:.4f} "
              f"loss={running:.3f} {rec['seconds']:.1f}s", flush=True)
        best = max(best, train_acc)
        if max_wall_seconds is not None and (time.time() - t0) >= float(max_wall_seconds):
            rec["stopped_by_wallclock"] = True
            break
    test_acc = _eval(model, test_loader, device) if eval_test else None
    n_params = int(sum(p.numel() for p in model.parameters()))
    result = {
        "method": "tet", "dataset": dataset, "seed": seed, "protocol": "official_loss",
        "metric_kind": "rate", "acc": test_acc,
        "silent_rate": None, "tie_rate": None,
        "epochs": epochs, "time_steps": time_steps, "lr": lr,
        "history": history, "elapsed_seconds": time.time() - t0,
        "n_params": n_params,
        "stopped_by_wallclock": bool(
            max_wall_seconds is not None and (time.time() - t0) >= float(max_wall_seconds)),
        "eval_test": bool(eval_test),
        "paper": "Deng et al., ICLR 2022",
        "note": "率编码 + 官方 TET 损失；不得与严格 TTFS 混为一谈",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"TET test acc={test_acc} -> {out_path}", flush=True)
    return result


def build_parser():
    p = argparse.ArgumentParser(description="官方 TET 损失的静态图像训练")
    p.add_argument("--dataset", default="cifar10", choices=["mnist", "fmnist", "cifar10"])
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=1000, help="官方脚本默认种子")
    p.add_argument("--time", type=int, default=6)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--means", type=float, default=1.0)
    p.add_argument("--lamb", type=float, default=1e-3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--data_root", default=None)
    p.add_argument("--out", default=None)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.data_root) if args.data_root else REPO / "data"
    out = Path(args.out) if args.out else Path("runs/compare/tet") / args.dataset / f"seed_{args.seed}.json"
    run_tet(args.dataset, args.epochs, args.batch, args.seed, args.time,
            args.lr, args.means, args.lamb, out, args.device, root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
