"""注入路径的对照验证：训练一个真实模型，把**它自己的**权重走一遍注入流程。

目的
----
`inject_readout.py` 把闭式最优零和整数权重注入输出层后，S1 严格精度崩到 0.0046，
低于随机基线 0.0928。在下任何结论之前必须先排除「注入代码本身是错的」。

本脚本做一次**闭环对照**：
  1. 正常训练一个 TC-CRP（隐藏层 1024、K=1、分级开、seed 2026）；
  2. 用未改动的 `_output_forward` 量一次严格精度 → 记为 A；
  3. 把训练得到的 `output.mu` 原样经 `inject_readout.inject()` 注入一次 → 再量一次 → 记为 B。

若 A == B，则注入路径正确（拷贝、清缓存、形状、零和都没问题），
`inject_readout.py` 里观察到的崩塌就是**权重本身的**性质，而不是代码 bug。

顺带还能量出一个关键量：**训练所得权重与闭式最优权重的尺度差**。
`inject_readout.py` 用 `max|W| = B` 做全局定标，这个**绝对尺度**决定输出层到底会不会发放
（阈值固定为 v_th=24）。若训练的 max|μ| 与 B 差一个量级，那么注入实验必然被尺度效应主导。

用法：
    python -m snn_cuda.experiments.inject_control --n_hidden 1024 --epochs 10
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.experiments.inject_readout import inject, run_forward
from snn_cuda.experiments.width_sweep import count_first_acc, strict_first_acc
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def build(seed: int, args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10, k_per_class=1,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=args.v_th, v_th_hidden=args.v_th_hidden,
        tau_ticks=200, tmbr_ticks=20, refract_ticks=2,
        theta_spread=4, hidden_theta_spread=8, mu_max=args.mu_max,
        max_pairs=args.gain_max, gain_delta=args.gain_delta, gain_max=args.gain_max,
        use_graded_transfer=True,
        freeze_hidden=True, neuron_model="bio", seed=seed, device="cuda",
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="注入路径的闭环对照")
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--gain_delta", type=int, default=256)
    p.add_argument("--gain_max", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default="runs/agg_iter/inject_control.json")
    args = p.parse_args(argv)

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = build(args.seed, args)
    trainer = TCCRPTrainer(cfg)

    print(f"训练 {args.epochs} 轮（隐藏层 {args.n_hidden}、K=1、分级开）…", flush=True)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        st = trainer.train_epoch(loaders["train"])
        print(f"  轮 {ep:>2}: 搬动/批={st['applied_per_batch_out']:.1f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    # A：未改动的路径
    fA, cA, yA = run_forward(trainer, loaders["test"], args.max_test)
    accA = strict_first_acc(fA, yA, 10, 1, cfg.t_max)
    cntA = count_first_acc(fA, cA, yA, 10, 1, cfg.t_max)

    mu_before = trainer.output.mu.clone()
    mu_max_before = trainer.output.mu_max
    scale = int(mu_before.abs().max().item())

    # B：走一遍注入流程（原样拷回）
    audit = inject(trainer, mu_before.t().contiguous(), mu_max_before)
    fB, cB, yB = run_forward(trainer, loaders["test"], args.max_test)
    accB = strict_first_acc(fB, yB, 10, 1, cfg.t_max)
    cntB = count_first_acc(fB, cB, yB, 10, 1, cfg.t_max)

    print("\n" + "=" * 78)
    print(f"  A 未改动路径      : 严格 {accA:.4f}  计数 {cntA:.4f}")
    print(f"  B 走注入流程      : 严格 {accB:.4f}  计数 {cntB:.4f}")
    print(f"  逐位一致          : {repr(accA) == repr(accB) and repr(cntA) == repr(cntB)}")
    print(f"  权重逐位一致      : {bool(torch.equal(mu_before, trainer.output.mu))}")
    print(f"  注入后审计        : {audit}")
    print(f"\n  训练所得权重的 max|μ| = {scale}（阈值 v_th={args.v_th}）")

    ok = (repr(accA) == repr(accB)) and bool(torch.equal(mu_before, trainer.output.mu))
    print(f"  → 注入路径{'可用' if ok else '有问题（结论不可用）'}")

    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "strict_untouched": accA, "count_untouched": cntA,
                   "strict_injected": accB, "count_injected": cntB,
                   "weights_equal": bool(torch.equal(mu_before, trainer.output.mu)),
                   "audit": audit, "trained_max_abs_mu": scale,
                   "injection_ok": ok}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
