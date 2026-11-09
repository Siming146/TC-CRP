"""E1：共模扰动实验 —— 检验"带符号零和守恒 ⇒ 共模免疫"在真实网络上的可见后果。

背景（`analyze.md` 命题 6.1）：神经元电流 $I_i(x)=\\sum_j\\mu_{ij}x_j$ 对所有共模扰动
$x\\mapsto x+c\\mathbf{1}$ 不变，**当且仅当** $\\sum_j\\mu_{ij}=0$。这里的"共模"落到我们的
时间编码上就是"所有像素整体变亮"——像素值加 $\\Delta$ 之后，每条输入线的脉冲时刻整体提前。

于是可以做一个直接的对照实验：

* **零和组**（`offset=0`，就是本机制的权重）：行和恒为 0，理论预测共模不改变任何神经元的
  电流，因此**首脉冲名次与精度应当基本不变**；
* **非零和组**（`offset=c`，把同一份权重每行整体加常数、再夹到 $\\pm\\mu_{\\max}$）：行和变成
  $c\\cdot F$，共模会给电流带来 $c\\cdot\\Delta\\cdot F$ 的漂移，理论预测名次会被推着走。

**诚实标注**：非零和组是对**同一份训练好的权重**做了破坏性改造（不是独立训练的模型），
所以它检验的是"命题 6.1 的直接推论在真实网络上可见"，而不是"两种训练范式谁更好"。

用法：
    bash tests/run_tests.sh snn_cuda/experiments/run_e1_commonmode.py --epochs 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def evaluate_with_common_mode(trainer: TCCRPTrainer, loader, delta: int,
                              max_batches: int | None = None) -> dict:
    """把测试集的像素值整体加 ``delta``（共模）后再评估。"""
    cfg = trainer.cfg
    correct = total = silent = tie = 0
    first_sum = 0.0
    for bi, (counts, labels) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        counts = counts.to(trainer.device)
        labels = labels.to(trainer.device)
        if delta:
            counts = (counts.to(torch.int32) + int(delta)).clamp_(0, 255)
        offsets, units, _ = trainer.encode(counts)
        fwd = trainer.forward(offsets, units)
        first = fwd["first_output"]
        pred, decidable, n_win, min_t = trainer.strict_ttfs_predict(first, cfg.t_max)
        b = labels.shape[0]
        total += b
        correct += int(((pred == labels) & decidable).sum().item())
        silent += int((min_t >= cfg.t_max).sum().item())
        tie += int((n_win > 1).sum().item())
        first_sum += float(first.to(torch.float32).mean().item()) * b
    n = max(1, total)
    return {"acc": correct / n, "silent_rate": silent / n, "tie_rate": tie / n,
            "first_mean": first_sum / n, "n": total}


def break_conservation(trainer: TCCRPTrainer, offset: int) -> dict:
    """把两层的权重每行整体加 ``offset`` 并夹到边界，从而破坏行和为零。"""
    with torch.no_grad():
        for layer in (trainer.hidden, trainer.output):
            layer.mu.add_(int(offset)).clamp_(-layer.mu_max, layer.mu_max)
            layer.invalidate()
    return trainer.audit()


def main() -> int:
    ap = argparse.ArgumentParser(description="E1 共模扰动实验")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max_train", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--deltas", type=int, nargs="+", default=[0, 32, 64, 96])
    ap.add_argument("--offsets", type=int, nargs="+", default=[0, 1, 2],
                    help="每行整体加的常数：0 = 零和（本机制），>0 = 破坏守恒的对照")
    ap.add_argument("--eval_batches", type=int, default=20)
    ap.add_argument("--tag", default="e1_commonmode")
    args = ap.parse_args()

    cfg = TCCRPConfig(seed=2026, mu_max=4, tau_ticks=200, v_th=16, v_th_hidden=8,
                      theta_spread=4, freeze_hidden=True, max_pairs=1)
    trainer = TCCRPTrainer(cfg)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)

    print(f"训练 {args.epochs} 轮（8192 样本、冻结隐藏层）……", flush=True)
    for ep in range(1, args.epochs + 1):
        stats = trainer.train_epoch(loaders["train"], max_pairs=1)
        print(f"  epoch {ep}: train_acc={stats['train_acc']:.4f}", flush=True)

    # 保存训练好的零和权重；每一组对照都从同一份权重出发
    base_hidden = trainer.hidden.mu.clone()
    base_output = trainer.output.mu.clone()
    rows = []
    for offset in args.offsets:
        with torch.no_grad():
            trainer.hidden.mu.copy_(base_hidden)
            trainer.output.mu.copy_(base_output)
            trainer.hidden.invalidate()
            trainer.output.invalidate()
        if offset:
            audit = break_conservation(trainer, offset)
            print(f"[对照] 破坏守恒 offset={offset}：行和违反行数(hidden,output)="
                  f"({audit['hidden']['violating_rows']},{audit['output']['violating_rows']})",
                  flush=True)
        for delta in args.deltas:
            res = evaluate_with_common_mode(trainer, loaders["test"], delta,
                                            max_batches=args.eval_batches)
            res.update({"offset": offset, "delta": delta})
            rows.append(res)
            print(f"offset={offset} delta=+{delta:3d}  acc={res['acc']:.4f} "
                  f"silent={res['silent_rate']:.3f} tie={res['tie_rate']:.3f} "
                  f"first_mean={res['first_mean']:.1f}", flush=True)

    out = Path("runs/tccrp") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "e1.json").write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    print(f"结果已写入 {out / 'e1.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
