"""探针：多核读出——给每个类别配 K 个神经元，各自来自不同核空间里解出的闭式解方向。

严格 TTFS 的定义是「取最早越阈的那个神经元，它的类别就是预测」。给每类配 K 个神经元之后，
这条定义一字不改：仍然是 10K 个神经元竞争、取最早的那个。区别只在于每个类别现在有 K 个
不同视角的检测器（不同核空间、不同偏置），而不是一个。

动机来自实测的单核 trade-off（全量 60000 训练特征、严格首事件读出）：

| 核 | 线性读出 | 首事件读出 | 兑现率 |
|---|---|---|---|
| exp50 | 0.7613 | 0.6946 | 91% |
| exp100 | 0.7816 | 0.6728 | 86% |
| exp200 | 0.8032 | 0.6226 | 78% |

核越平缓线性可分性越高，但首事件读出兑现得越少。把几个核的检测器并进同一个竞争场，
就有机会同时吃到这两条曲线。

全程无梯度：权重来自最小二乘闭式解（矩阵运算），量化是四舍五入，判决是严格首事件竞争。
"""
from __future__ import annotations

import argparse
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="探针：多核读出（每类 K 个神经元）")
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--scale", type=int, nargs="+", default=[24, 32])
    p.add_argument("--ratio", type=float, default=2.0)
    p.add_argument("--phi", nargs="+", default=["exp50", "exp100", "exp200", "exp400"])
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=2026)
    return p


def build_cfg(args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        freeze_hidden=True, theta_spread=args.theta_spread,
        neuron_model="bio", v_th=16, tau_ticks=args.tau_ticks,
        tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        v_th_hidden=args.v_th_hidden, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=4, max_pairs=1, transfer_mode="conserved",
        gain_delta=16, gain_max=4, seed=args.seed, device="cuda",
    )


def append_bias_line(tape: torch.Tensor) -> torch.Tensor:
    one = torch.zeros((tape.shape[0], tape.shape[1], 1), dtype=tape.dtype, device=tape.device)
    one[0] = 1
    return torch.cat([tape, one], dim=2)


@torch.no_grad()
def hidden_first(trainer: TCCRPTrainer, loader):
    fs, ys = [], []
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        _t1, _v1, f1, _n1 = trainer.ext.lif_bio_forward_csr(
            offsets, units, trainer.hidden.weight_t(), trainer.theta_hidden_vec,
            trainer.cfg.v_th, trainer.cfg.tau_ticks, trainer.cfg.tmbr_ticks, trainer.cfg.refract_ticks)
        fs.append(f1.float().cpu())
        ys.append(labels)
    return torch.cat(fs), torch.cat(ys)


def phi_transform(f: torch.Tensor, mode: str, t_max: int) -> torch.Tensor:
    x = f.float()
    if mode.startswith("exp"):
        return torch.exp(-x / float(mode[3:]))
    if mode == "linear":
        return (t_max - x).clamp(min=0.0)
    if mode == "rank":
        r = x.argsort(dim=1).argsort(dim=1).float()
        return 1.0 - r / max(1, x.shape[1])
    raise ValueError(mode)


@torch.no_grad()
def closed_form(X_tr, y_tr, ridge):
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp(min=1e-6)
    X = (X_tr - mu) / sd
    X = torch.cat([X, torch.ones(X.shape[0], 1)], dim=1)
    Y = torch.nn.functional.one_hot(y_tr.long(), 10).float()
    W = torch.linalg.solve(X.t() @ X + ridge * torch.eye(X.shape[1]), X.t() @ Y)
    return W[:-1].t().contiguous(), W[-1].contiguous(), mu, sd


def quantize_joint(w_core, b, scale):
    m = torch.maximum(w_core.abs().max(), b.abs().max()).clamp(min=1e-9)
    return torch.cat([torch.round(w_core / m * scale).to(torch.int32),
                      torch.round(b / m * scale).to(torch.int32).unsqueeze(1)], dim=1)


@torch.no_grad()
def eval_multi(trainer: TCCRPTrainer, loader, w_t, thetas, n_class: int, k: int) -> dict:
    """w_t: (H+1, n_class*k) 的转置权重；行按「类外层」排列，所以 idx // k 就是类别。"""
    cfg = trainer.cfg
    correct = dec = total = silent = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        t1, _v1, _f1, _n1 = hidden_first_batch(trainer, counts)
        t1 = append_bias_line(t1)
        _t2, _v2, f2, _n2 = trainer.ext.lif_bio_forward_dense(
            t1, w_t, thetas, cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
        pred_idx, decidable, n_win, min_t = TCCRPTrainer.strict_ttfs_predict(f2.cpu(), cfg.t_max)
        pred = (pred_idx // k).to(torch.int64)
        lab = labels.cpu()
        total += lab.shape[0]
        correct += int(((pred == lab) & decidable).sum().item())
        dec += int(decidable.sum().item())
        silent += int((min_t >= cfg.t_max).sum().item())
    n = max(1, total)
    return {"acc": correct / n, "dec_rate": dec / n, "inner": correct / max(1, dec),
            "silent": silent / n}


@torch.no_grad()
def hidden_first_batch(trainer: TCCRPTrainer, counts):
    cfg = trainer.cfg
    offsets, units, _ = trainer.encode(counts)
    return trainer.ext.lif_bio_forward_csr(
        offsets, units, trainer.hidden.weight_t(), trainer.theta_hidden_vec,
        cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = build_cfg(args)
    trainer = TCCRPTrainer(cfg)
    print("=" * 120)
    print(f"多核读出探针  规模={args.max_train}  结构 784-{cfg.n_hidden}-10（隐藏层冻结）  "
          f"核空间={args.phi}  种子={cfg.seed}")

    t0 = time.time()
    f_tr, y_tr = hidden_first(trainer, loaders["train"])
    print(f"训练特征收集完成（{time.time() - t0:.0f}s）：{tuple(f_tr.shape)}")

    per_space = {}
    for mode in args.phi:
        q_tr = phi_transform(f_tr, mode, cfg.t_max)
        w_core, b, mu, sd = closed_form(q_tr, y_tr, args.ridge)
        # 单核的线性读出，用于判断每个核各自的信息量
        per_space[mode] = (w_core, b)
        print(f"  [{mode}] 闭式解权重已解出（分量最大绝对值 {float(w_core.abs().max()):.4f}）")

    base_vec = trainer.theta_output_vec
    k_use = len(args.phi)

    print(f"\n[多核] 每类 {k_use} 个神经元（每个核空间一个），严格首事件竞争")
    print(f"  {'scale':>5} {'v_th':>5} {'严格精度':>9} {'可判率':>8} {'可判内':>8} {'静默':>7}")
    best = (0.0, 0, 0)
    for sc in args.scale:
        vth = int(round(args.ratio * sc))
        mats = [quantize_joint(per_space[m][0], per_space[m][1], sc) for m in args.phi]
        # 按「类外层」排列：stack 到 dim=1 后 reshape，使第 c 类的 k 个检测器相邻
        stacked = torch.stack(mats, dim=1).reshape(10 * k_use, -1)
        w_t = stacked.t().contiguous().to(trainer.device)
        thetas = (vth + (base_vec - cfg.v_th)).clamp(min=1).to(torch.int32).repeat(k_use)
        r = eval_multi(trainer, loaders["test"], w_t, thetas, 10, k_use)
        print(f"  {sc:>5} {vth:>5} {r['acc']:>9.4f} {r['dec_rate']:>8.4f} {r['inner']:>8.4f} {r['silent']:>7.4f}")
        if r["acc"] > best[0]:
            best = (r["acc"], sc, vth)

    print(f"\n  → 多核最优：scale={best[1]} v_th={best[2]} 严格精度 {best[0]:.4f}")
    print(f"    对照：单核最好的 exp50+scale24 = 0.6946（全量）；学习 40 轮 = 0.6368")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
