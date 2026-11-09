"""探针：保持完整 SNN 与 TTFS 训练不变，只把最后的聚合方式从「首事件」换成别的。

动机（来自人类反馈）：把输出层换成线性判别式会让训练不统一——隐藏层走 SNN 前向、输出层却解一次
最小二乘，而且那 10 个神经元不再是神经元。正确的改法是：网络结构（含输出层 10 个 LIF 神经元）
与训练规则（守恒整数转移、名次竞争）全部保持，**只换最后一步「怎么从输出层读出类别」**。

内核已经返回了足够多的聚合量，本探针把它们逐一试过：
    first_output  (B, 10)     每个输出神经元首次越阈时刻   -> 首事件读出（原口径）
    count_output  (B, 10)     整个窗口内的发放次数         -> 发放率读出
    volt_output   (T, B, 10)  膜电位轨迹                   -> 峰值 / 末值 / 积分
    tape_output   (T, B, 10)  脉冲磁带                     -> 末次发放、发放间隔
所有读出都只用这 10 个输出神经元自己的量，不改结构、不改训练。
"""
from __future__ import annotations

import argparse
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="探针：只换最后聚合方式的读出对比")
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
    p.add_argument("--seed", type=int, default=2026)
    return p


def build_cfg(args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        freeze_hidden=True, theta_spread=args.theta_spread,
        neuron_model="bio", v_th=args.v_th, tau_ticks=args.tau_ticks,
        tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        v_th_hidden=args.v_th_hidden, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=args.mu_max, max_pairs=1, transfer_mode="conserved",
        gain_delta=16, gain_max=4, seed=args.seed, device="cuda",
    )


@torch.no_grad()
def eval_all_readouts(trainer: TCCRPTrainer, loader) -> dict:
    """对同一份训练好的权重，穷举「最后聚合」方式。全部只用输出层那 10 个神经元自己的量。"""
    cfg = trainer.cfg
    T = cfg.t_max
    acc = {k: 0 for k in ("first_strict", "count", "volt_peak", "volt_last",
                          "volt_sum", "last_spike", "first_then_count", "count_then_first")}
    dec = silent = tie = total = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        fwd = trainer.forward(offsets, units)
        first = fwd["first_output"]                 # (B, 10) 首脉冲时刻，静默 = T
        cnt = fwd["count_output"].float()           # (B, 10) 发放次数
        volt = fwd["volt_output"].float()           # (T, B, 10)
        tape = fwd["tape_output"].float()           # (T, B, 10) 0/1
        lab = labels.cpu()
        total += lab.shape[0]

        # 1) 首事件（严格口径：并列或静默都算错）
        pred, decidable, n_win, min_t = TCCRPTrainer.strict_ttfs_predict(first.cpu(), T)
        dec += int(decidable.sum())
        silent += int((min_t >= T).sum())
        tie += int((n_win > 1).sum())
        acc["first_strict"] += int(((pred == lab) & decidable).sum())

        # 2) 发放率：谁在窗口内发放得最多
        acc["count"] += int((cnt.argmax(1).cpu() == lab).sum())

        # 3) 膜电位峰值
        acc["volt_peak"] += int((volt.amax(dim=0).argmax(1).cpu() == lab).sum())

        # 4) 膜电位末值（窗口结束时谁最高）
        acc["volt_last"] += int((volt[-1].argmax(1).cpu() == lab).sum())

        # 5) 膜电位在窗口上的积分
        acc["volt_sum"] += int((volt.sum(dim=0).argmax(1).cpu() == lab).sum())

        # 6) 末次发放时刻（越晚越好）
        has = tape.cumsum(dim=0) > 0
        last = (T - 1) - (has.flip(0).cumsum(0) > 0).float().sum(dim=0)   # (B, 10)
        acc["last_spike"] += int((last.argmax(1).cpu() == lab).sum())

        # 7) 先比发放次数，次数并列时再比首事件（词序）
        key = cnt * (T + 1) + (T - first.float())                          # 次数优先，其次更早
        acc["first_then_count"] += int((key.argmax(1).cpu() == lab).sum())

        # 8) 先比首事件，并列时再比发放次数
        key2 = -(first.float()) * 1000.0 + cnt
        acc["count_then_first"] += int((key2.argmax(1).cpu() == lab).sum())

    n = max(1, total)
    out = {k: v / n for k, v in acc.items()}
    out["_dec"] = dec / n
    out["_silent"] = silent / n
    out["_tie"] = tie / n
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = build_cfg(args)
    trainer = TCCRPTrainer(cfg)
    print("=" * 112)
    print(f"只换最后聚合方式的读出对比  规模={args.max_train} × {args.epochs} 轮  "
          f"结构 784-{cfg.n_hidden}-{cfg.n_out}（完整 SNN，输出层仍是 10 个 LIF 神经元）  "
          f"v_th={cfg.v_th}/{cfg.v_th_hidden}  mu_max={cfg.mu_max}  种子={cfg.seed}")

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        trainer.train_epoch(loaders["train"])
    print(f"训练完成（{time.time() - t0:.0f}s，训练规则未改：守恒整数转移 + 名次竞争）")

    r = eval_all_readouts(trainer, loaders["test"])
    print(f"\n[同一份权重的 8 种读出]")
    print(f"  1) 首事件（严格，并列/静默算错）   = {r['first_strict']:.4f}   "
          f"可判率 {r['_dec']:.4f}  可判内 {r['first_strict'] / max(r['_dec'], 1e-9):.4f}  静默 {r['_silent']:.4f}")
    print(f"  2) 发放率 argmax(发放次数)         = {r['count']:.4f}")
    print(f"  3) 膜电位峰值                      = {r['volt_peak']:.4f}")
    print(f"  4) 膜电位末值                      = {r['volt_last']:.4f}")
    print(f"  5) 膜电位积分                      = {r['volt_sum']:.4f}")
    print(f"  6) 末次发放时刻                    = {r['last_spike']:.4f}")
    print(f"  7) 先比发放次数、并列再比首事件    = {r['first_then_count']:.4f}")
    print(f"  8) 先比首事件、并列再比发放次数    = {r['count_then_first']:.4f}")

    best = max(r["count"], r["volt_peak"], r["volt_last"], r["volt_sum"],
               r["last_spike"], r["first_then_count"], r["count_then_first"])
    print(f"\n  非首事件读出中最好的 = {best:.4f}（首事件严格口径 = {r['first_strict']:.4f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
