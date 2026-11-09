"""Synaptic balancing（Stock et al., PLoS Comp Biol 2022）不是分类学习器。

对照实验：先用普通 SGD 训一个与 TC-CRP 同宽的浮点 MLP，再做减性归一化
（每行权重减去均值，行和变为 0——这是守恒量在前馈网上的直接对应），
报告重整前后的测试精度是否保持。官方仓库训练的是循环网络上的任务保持变换，
不能当成 MNIST 分类基线。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from snn_cuda.data import DATASET_FLAT_SIZE, make_image_loaders


class MLP(nn.Module):
    def __init__(self, n_in: int, n_hidden: int = 256, n_out: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(n_in, n_hidden)
        self.fc2 = nn.Linear(n_hidden, n_out)

    def forward(self, x):
        x = x.to(torch.float32) / 255.0
        return self.fc2(torch.relu(self.fc1(x)))


def _acc(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for counts, labels in loader:
            pred = model(counts.to(device)).argmax(1).cpu()
            correct += int(pred.eq(labels).sum().item())
            total += int(labels.size(0))
    return correct / max(total, 1)


def _zero_sum_rows(module: nn.Linear) -> None:
    with torch.no_grad():
        module.weight -= module.weight.mean(dim=1, keepdim=True)


def run_balancing(dataset: str, epochs: int, batch: int, seed: int,
                  out_path: Path, device: str) -> dict:
    torch.manual_seed(seed)
    loaders = make_image_loaders(dataset, batch_size=batch, seed=1701)
    n_in = DATASET_FLAT_SIZE[dataset]
    model = MLP(n_in).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for counts, labels in loaders["train"]:
            opt.zero_grad()
            loss = loss_fn(model(counts.to(device)), labels.to(device))
            loss.backward()
            opt.step()
        print(f"[balancing {dataset} {epoch}/{epochs}] val={_acc(model, loaders['val'], device):.4f}",
              flush=True)
    acc_before = _acc(model, loaders["test"], device)
    _zero_sum_rows(model.fc1)
    _zero_sum_rows(model.fc2)
    acc_after = _acc(model, loaders["test"], device)
    result = {
        "method": "synaptic_balancing", "dataset": dataset, "seed": seed,
        "protocol": "posthoc_subtractive_norm",
        "metric_kind": "mlp_rate",
        "acc_before": acc_before, "acc_after": acc_after,
        "acc": acc_after,
        "epochs": epochs, "elapsed_seconds": time.time() - t0,
        "paper": "Stock et al., PLoS Computational Biology 2022",
        "note": "不是分类学习器；报告守恒重整是否保持任务精度",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"balancing {dataset}: before={acc_before:.4f} after={acc_after:.4f}", flush=True)
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mnist", choices=["mnist", "fmnist", "cifar10"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    out = Path(args.out) if args.out else Path("runs/compare/synaptic_balancing") / args.dataset / f"seed_{args.seed}.json"
    run_balancing(args.dataset, args.epochs, args.batch, args.seed, out, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
