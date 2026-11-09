"""可复现性校验：同一配置重复 R 次，逐位比对准确率与搬动量。

背景
----
§6.47 之前所有单次运行之间的比较（graded vs constant、hidden 512 vs 1024 …）
都默认「同 seed 同配置 = 同结果」。该假设被证伪：
``DataLoader(shuffle=True)`` 走的是**全局** torch RNG，而 ``make_image_loaders``
当时没有种全局种子（模型初始化用的是自己的 ``torch.Generator``），
于是两次运行看到了不同的样本顺序。

``make_image_loaders`` 现在在入口处 ``torch.manual_seed(seed)``。
本脚本有两个模式：

  * 默认（验收模式）：同配置跑 R 次，要求 strict / count 准确率**逐位相同**、
    每 epoch 搬动量序列**逐项相同**。任何一项不同即判定修复失效，返回码 1。
  * ``--random_data_order``（噪声底座模式）：每次重复用 ``torch.seed()`` 抽一个
    随机数据顺序，**复现修复前的协议**，用来量化「不受控数据顺序」到底贡献多大方差，
    从而判断历史结论里哪些 δ 小于噪声底座、必须重测。

用法：
    python -m snn_cuda.experiments.repro_check --repeats 2
    python -m snn_cuda.experiments.repro_check --repeats 6 --random_data_order
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer
from snn_cuda.experiments.width_sweep import collect, count_first_acc, strict_first_acc


def build(seed: int, args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10, k_per_class=args.k,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=args.v_th, v_th_hidden=args.v_th_hidden,
        tau_ticks=args.tau_ticks, tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        theta_spread=args.theta_spread, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=args.mu_max, max_pairs=args.max_pairs,
        gain_delta=args.gain_delta, gain_max=args.gain_max,
        use_graded_transfer=not args.no_graded_transfer,
        freeze_hidden=True, neuron_model="bio", seed=seed, device="cuda",
    )


def one_run(seed: int, args) -> dict:
    """跑一次完整训练 + 测试，返回全部可观测标量/序列。"""
    loaders = make_image_loaders(
        "mnist", batch_size=args.batch, v_max=255, max_train=args.max_train,
        seed=torch.seed() if args.random_data_order else args.data_seed,
    )
    cfg = build(seed, args)
    tr = TCCRPTrainer(cfg)
    per_epoch = []
    for _ in range(args.epochs):
        st = tr.train_epoch(loaders["train"])
        per_epoch.append(float(st["applied_per_batch_out"]))
    first, count, y = collect(tr, loaders["test"], args.max_test)
    out = {
        "strict": strict_first_acc(first, y, cfg.n_out, args.k, cfg.t_max),
        "count": count_first_acc(first, count, y, cfg.n_out, args.k, cfg.t_max),
        "applied_per_epoch": per_epoch,
    }
    del tr
    torch.cuda.empty_cache()
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="同配置重复运行的可复现性验收 / 噪声底座")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--random_data_order", action="store_true",
                   help="每次重复抽随机数据顺序，复现修复前协议（噪声底座模式）")
    p.add_argument("--seed", type=int, default=2026, help="权重初始化种子")
    p.add_argument("--data_seed", type=int, default=1701, help="数据顺序种子")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--max_pairs", type=int, default=4)
    p.add_argument("--gain_delta", type=int, default=256)
    p.add_argument("--gain_max", type=int, default=4)
    p.add_argument("--no_graded_transfer", action="store_true")
    p.add_argument("--out", default="runs/agg_iter/repro_check.json")
    args = p.parse_args(argv)

    mode = "噪声底座（随机数据顺序）" if args.random_data_order else "验收（固定数据顺序）"
    print(f"模式: {mode}")
    print(f"配置: hidden={args.n_hidden} K={args.k} epochs={args.epochs} "
          f"graded={not args.no_graded_transfer} 权重种子={args.seed} "
          f"数据种子={'随机' if args.random_data_order else args.data_seed}  "
          f"重复 {args.repeats} 次\n", flush=True)

    runs = []
    for r in range(args.repeats):
        out = one_run(args.seed, args)
        runs.append(out)
        print(f"  第 {r+1} 次: strict={out['strict']:.6f}  count={out['count']:.6f}  "
              f"末轮搬动/批={out['applied_per_epoch'][-1]:.4f}", flush=True)

    strict_ok = len({repr(r["strict"]) for r in runs}) == 1
    count_ok = len({repr(r["count"]) for r in runs}) == 1
    moves_ok = len({repr(r["applied_per_epoch"]) for r in runs}) == 1
    ok = strict_ok and count_ok and moves_ok

    s = [r["strict"] for r in runs]
    c = [r["count"] for r in runs]
    spread = max(s) - min(s)
    summary = {
        "strict_identical": strict_ok, "count_identical": count_ok,
        "moves_identical": moves_ok,
        "strict_mean": statistics.mean(s),
        "strict_std": statistics.stdev(s) if len(s) > 1 else 0.0,
        "strict_spread": spread,
        "count_mean": statistics.mean(c),
        "count_std": statistics.stdev(c) if len(c) > 1 else 0.0,
    }

    print("\n" + "=" * 72)
    print(f"  strict 逐位一致: {strict_ok}")
    print(f"  count  逐位一致: {count_ok}")
    print(f"  搬动量序列一致 : {moves_ok}")
    print(f"  strict 均值     : {summary['strict_mean']:.6f}"
          f" ± {summary['strict_std']:.6f}")
    print(f"  strict 极差     : {spread:.6f}")
    if args.random_data_order:
        print(f"  → 修复前协议的噪声底座 ≈ ±{summary['strict_std']:.4f}（std）"
              f" / {spread:.4f}（极差）")
    else:
        print(f"  → {'可复现' if ok else '不可复现（修复未生效）'}")

    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "runs": runs, "summary": summary,
                   "reproducible": ok}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    if args.random_data_order:
        return 0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
