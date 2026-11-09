"""探针：输出层每类 K 个神经元 + 只换最后聚合方式（完整 SNN、TTFS 训练不变）。

人类认可的方向：网络结构（含输出层 LIF 神经元）与训练规则（守恒整数转移 + 名次竞争）全部保持，
只换「怎么从输出层读出类别」。实测 K=1（10 个神经元）时最好的聚合是
「发放次数优先、并列时用首事件打破」＝ 0.6193（8192 档），短板是输出层的信息宽度。

本探针把 K 从 1 扫到 8，四种聚合方式全试。全部只用输出层神经元自己的两个量
（首事件时刻、窗口内发放次数），不引入任何新的可学习参数。
"""
from __future__ import annotations

import argparse
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer

MODES = ["first", "count", "count_first", "first_count"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="探针：每类 K 个输出神经元 + 换聚合方式")
    p.add_argument("--max_train", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--v_th", type=int, default=16)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--k_list", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--seed", type=int, default=2026)
    return p


def build_cfg(args, k: int) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10, k_per_class=k,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        freeze_hidden=True, theta_spread=args.theta_spread,
        neuron_model="bio", v_th=args.v_th, tau_ticks=args.tau_ticks,
        tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        v_th_hidden=args.v_th_hidden, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=args.mu_max, max_pairs=1, transfer_mode="conserved",
        gain_delta=16, gain_max=4, seed=args.seed, device="cuda",
    )


@torch.no_grad()
def evaluate_modes(trainer: TCCRPTrainer, loader) -> dict:
    cfg = trainer.cfg
    acc = {m: 0 for m in MODES}
    dec = 0
    total = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        fwd = trainer.forward(offsets, units)
        first = fwd["first_output"].cpu()
        cnt = fwd["count_output"].cpu()
        lab = labels.cpu()
        total += lab.shape[0]
        for m in MODES:
            pred, decidable = TCCRPTrainer.multi_unit_predict(
                first, cnt, cfg.n_out, cfg.k_per_class, cfg.t_max, m)
            acc[m] += int(((pred == lab) & decidable).sum().item())
            if m == "first":
                dec += int(decidable.sum().item())
    n = max(1, total)
    out = {m: acc[m] / n for m in MODES}
    out["_dec"] = dec / n
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    print("=" * 116)
    print(f"每类 K 个输出神经元 × 只换聚合方式  规模={args.max_train} × {args.epochs} 轮  "
          f"结构 784-{args.n_hidden}-10K（完整 SNN；训练规则未改：守恒整数转移 + 名次竞争）")

    print(f"\n  {'K':>3} {'输出神经元':>8} | " +
          " ".join(f"{m:>13}" for m in MODES) + f" | {'首事件可判率':>12}")
    best = (0.0, 0, "")
    for k in args.k_list:
        cfg = build_cfg(args, k)
        trainer = TCCRPTrainer(cfg)
        t0 = time.time()
        for _ in range(args.epochs):
            trainer.train_epoch(loaders["train"])
        r = evaluate_modes(trainer, loaders["test"])
        print(f"  {k:>3} {cfg.n_out * k:>8} | " +
              " ".join(f"{r[m]:>13.4f}" for m in MODES) +
              f" | {r['_dec']:>12.4f}   ({time.time() - t0:.0f}s)")
        for m in MODES:
            if r[m] > best[0]:
                best = (r[m], k, m)

    print(f"\n  → 最优：K={best[1]}（{10 * best[1]} 个输出神经元）聚合={best[2]} 测试精度 {best[0]:.4f}")
    print(f"    对照：K=1 严格首事件 = 0.5854；K=1 最好聚合 = 0.6193；目标 0.85")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
