"""诊断：输出层那 10K 个 LIF 神经元的输出，信息容量到底有多大？

动机：在「完整 SNN + TTFS 训练不变、只换聚合」的框架下，实测最好成绩是 K=2 +
「发放次数优先、并列比首事件」= 0.7035（8192 档），而隐藏层特征本身的线性上界是 0.8738。
问题是：这 0.17 的差距，是「聚合函数没选好」，还是「输出层这 20 个神经元本身就装不下」？

做法：把输出层每个神经元的脉冲序列按时间分箱，统计每箱的发放次数（比单个总数保留更多时间结构），
再用一个**闭式统计解**去判它。这是**上界诊断**——闭式解只用来量信息容量，不是交付方案；
真正的交付方案仍然必须落在「只换聚合方式」上。
  * 若上界远高于 0.70，说明输出层里还有信息没被聚合出来，值得继续找聚合方式；
  * 若上界也在 0.70 附近，说明 10K 个输出神经元的输出容量就是瓶颈，必须动输出层的结构或宽度。
"""
from __future__ import annotations

import argparse
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="诊断：输出层脉冲序列的信息容量上界")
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
    p.add_argument("--k_per_class", type=int, default=2)
    p.add_argument("--n_bins", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=2026)
    return p


def build_cfg(args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10, k_per_class=args.k_per_class,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        freeze_hidden=True, theta_spread=args.theta_spread,
        neuron_model="bio", v_th=args.v_th, tau_ticks=args.tau_ticks,
        tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        v_th_hidden=args.v_th_hidden, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=args.mu_max, max_pairs=1, transfer_mode="conserved",
        gain_delta=16, gain_max=4, seed=args.seed, device="cuda",
    )


@torch.no_grad()
def collect_binned(trainer: TCCRPTrainer, loader, n_bins: int):
    """把输出层脉冲磁带按时间分成 n_bins 段，统计每段的发放次数：(N, n_bins * n_units)。"""
    cfg = trainer.cfg
    T = cfg.t_max
    step = T // n_bins
    feats, labels = [], []
    for counts, lab in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        fwd = trainer.forward(offsets, units)
        tape = fwd["tape_output"].float()                    # (T, B, U)
        view = tape[: step * n_bins].view(n_bins, step, tape.shape[1], tape.shape[2])
        binned = view.sum(dim=1)                             # (n_bins, B, U)
        feats.append(binned.permute(1, 0, 2).reshape(tape.shape[1], -1).cpu())
        labels.append(lab)
    return torch.cat(feats), torch.cat(labels), feats


@torch.no_grad()
def closed_form_acc(X_tr, y_tr, X_te, y_te, ridge):
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp(min=1e-6)
    Xa = (X_tr - mu) / sd
    Xa = torch.cat([Xa, torch.ones(Xa.shape[0], 1)], dim=1)
    Y = torch.nn.functional.one_hot(y_tr.long(), 10).float()
    W = torch.linalg.solve(Xa.t() @ Xa + ridge * torch.eye(Xa.shape[1]), Xa.t() @ Y)
    Xb = (X_te - mu) / sd
    Xb = torch.cat([Xb, torch.ones(Xb.shape[0], 1)], dim=1)
    return float(((Xb @ W).argmax(1) == y_te).float().mean().item())


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = build_cfg(args)
    trainer = TCCRPTrainer(cfg)
    print("=" * 112)
    print(f"输出层信息容量诊断  规模={args.max_train} × {args.epochs} 轮  "
          f"结构 784-{cfg.n_hidden}-{cfg.n_out * cfg.k_per_class}（每类 {cfg.k_per_class} 个 LIF 神经元）")
    print(f"训练规则：守恒整数转移 + 名次竞争（未改动）")

    t0 = time.time()
    for _ in range(args.epochs):
        trainer.train_epoch(loaders["train"])
    print(f"训练完成（{time.time() - t0:.0f}s）")

    # 各种聚合（只用输出层神经元自己的量，不加任何参数）
    first_all, cnt_all, labels_all = [], [], []
    with torch.no_grad():
        for counts, lab in loaders["test"]:
            counts = counts.to(trainer.device, non_blocking=True)
            offsets, units, _ = trainer.encode(counts)
            fwd = trainer.forward(offsets, units)
            first_all.append(fwd["first_output"].cpu())
            cnt_all.append(fwd["count_output"].cpu())
            labels_all.append(lab)
    first = torch.cat(first_all)
    cnt = torch.cat(cnt_all)
    y = torch.cat(labels_all)
    print(f"\n[无参数聚合]（只用输出层 10K 个神经元自己的量）")
    for m in ("first", "count", "count_first", "first_count"):
        pred, dec = TCCRPTrainer.multi_unit_predict(first, cnt, cfg.n_out, cfg.k_per_class, cfg.t_max, m)
        print(f"    {m:<13} = {float(((pred == y) & dec).float().mean()):.4f}")

    print(f"\n[上界诊断] 输出层脉冲序列按时间分箱后的发放次数 + 闭式统计解（仅量信息容量，非交付方案）")
    for nb in args.n_bins:
        Xtr, ytr, _ = collect_binned(trainer, loaders["train"], nb)
        Xte, yte, _ = collect_binned(trainer, loaders["test"], nb)
        acc = closed_form_acc(Xtr, ytr, Xte, yte, args.ridge)
        print(f"    {nb:>2} 个时间箱（{Xtr.shape[1]:>5} 维）  测试精度 = {acc:.4f}")

    print(f"\n  对照：隐藏层特征的线性上界 = 0.8738（8192 档）；目标 0.85")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
