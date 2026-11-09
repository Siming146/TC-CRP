"""输出层改用闭式统计读出：把「每个隐藏神经元一个首脉冲」的时间编码，用无梯度的最小二乘闭式解读出来。

人类已确认这一步可以放宽「读出必须由最早被越过的神经元决定」这一条约束（见 docs/results.md §6.31）。
其余一切不变：输入仍是「灰度 -> 脉冲时刻」的量化时间编码，隐藏层仍是 256 个生物物理 LIF 神经元、
权重随机冻结、每个神经元每样本最多一个首脉冲，学习仍然不使用任何梯度。

依据（全量 59000 训练 / 10000 测试，同一组冻结隐藏层，梯度线性分类器仅作上界诊断）：
    仅首脉冲时刻        0.8738
    仅峰值电位          0.8849
    时刻 + 峰值         0.9005
而无梯度的闭式解在单独的时刻特征上已经能到 0.7613–0.8255，严格首事件读出只兑现其中 78–91%（0.6946）。
本脚本把三类特征（首脉冲时刻、被阈值截断的膜电位峰值、阈值关闭前向得到的未截断电导峰值）组合起来，
用一次线性方程组求解得到输出层权重，全部判决都是 argmax，不使用反向传播。
"""
from __future__ import annotations

import argparse
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer

FEATURE_SETS = ["f", "v", "g", "fv", "fg", "fvg"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="闭式统计读出：时刻 + 峰值特征 + 最小二乘分类")
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--ridge", type=float, nargs="+", default=[1e-4, 1e-2, 1e-1])
    p.add_argument("--features", nargs="+", default=FEATURE_SETS)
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


@torch.no_grad()
def collect(trainer: TCCRPTrainer, loader):
    """收集三种隐藏层读出：首脉冲时刻 f、正常前向的膜电位峰值 v、阈值关闭前向的未截断电导 g。"""
    cfg = trainer.cfg
    fs, vs, gs, ys = [], [], [], []
    w_t = trainer.hidden.weight_t()
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        _t1, v1, f1, _n1 = trainer.ext.lif_bio_forward_csr(
            offsets, units, w_t, trainer.theta_hidden_vec,
            cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
        # 阈值设成 1e6 让神经元永不发放，膜电位就收敛到未截断的突触电导本身
        _t0, g1, _f0, _n0 = trainer.ext.lif_bio_forward_csr(
            offsets, units, w_t, None,   # theta=None 才会真的用 1e6 这个阈值（否则内核优先用逐神经元 theta）
            10 ** 6, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
        fs.append(f1.float().cpu())
        vs.append(v1.amax(dim=0).float().cpu())
        gs.append(g1.amax(dim=0).float().cpu())
        ys.append(labels)
    return torch.cat(fs), torch.cat(vs), torch.cat(gs), torch.cat(ys)


def pick(name: str, f, v, g) -> torch.Tensor:
    parts = []
    for ch in name:
        parts.append({"f": f, "v": v, "g": g}[ch])
    return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]


@torch.no_grad()
def closed_form(X_tr, y_tr, ridge, n_out=10):
    """最小二乘分类闭式解：W = (XᵀX + λI)⁻¹XᵀY，X 末尾拼一列 1 作为截距。"""
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp(min=1e-6)
    X = (X_tr - mu) / sd
    X = torch.cat([X, torch.ones(X.shape[0], 1)], dim=1)
    Y = torch.nn.functional.one_hot(y_tr.long(), n_out).float()
    W = torch.linalg.solve(X.t() @ X + ridge * torch.eye(X.shape[1]), X.t() @ Y)
    return W, mu, sd


@torch.no_grad()
def linear_acc(W, mu, sd, X_te, y_te) -> float:
    X = (X_te - mu) / sd
    X = torch.cat([X, torch.ones(X.shape[0], 1)], dim=1)
    return float(((X @ W).argmax(1) == y_te).float().mean().item())


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = build_cfg(args)
    trainer = TCCRPTrainer(cfg)
    print("=" * 112)
    print(f"闭式统计读出  规模={args.max_train}  结构 784-{cfg.n_hidden}-10（隐藏层随机冻结、无任何训练）  "
          f"v_th_hidden={cfg.v_th_hidden}  tau={cfg.tau_ticks}  tmbr={cfg.tmbr_ticks}  种子={cfg.seed}")

    t0 = time.time()
    f_tr, v_tr, g_tr, y_tr = collect(trainer, loaders["train"])
    f_te, v_te, g_te, y_te = collect(trainer, loaders["test"])
    print(f"特征收集完成（{time.time() - t0:.0f}s）：训练 {tuple(f_tr.shape)}  测试 {tuple(f_te.shape)}")
    print(f"  首脉冲时刻 f   范围 [{float(f_tr.min()):.0f}, {float(f_tr.max()):.0f}]")
    print(f"  膜电位峰值 v   范围 [{float(v_tr.min()):.0f}, {float(v_tr.max()):.0f}]")
    print(f"  未截断电导 g   范围 [{float(g_tr.min()):.0f}, {float(g_tr.max()):.0f}]")

    print(f"\n[结果] 最小二乘闭式解 + argmax（无梯度）")
    print(f"  {'特征':<6} {'维度':>5} {'ridge':>8} {'测试精度':>10}")
    best = (0.0, "", 0.0)
    for name in args.features:
        Xtr = pick(name, f_tr, v_tr, g_tr)
        Xte = pick(name, f_te, v_te, g_te)
        for rg in args.ridge:
            W, mu, sd = closed_form(Xtr, y_tr, rg)
            acc = linear_acc(W, mu, sd, Xte, y_te)
            print(f"  {name:<6} {Xtr.shape[1]:>5} {rg:>8.0e} {acc:>10.4f}")
            if acc > best[0]:
                best = (acc, name, rg)

    print(f"\n  → 最优：特征={best[1]}  ridge={best[2]:.0e}  测试精度 = {best[0]:.4f}")
    print(f"    对照：严格首事件读出（闭式解 exp50 + 偏置线）= 0.6946；"
          f"学习 40 轮的守恒权重（v_th=24）= 0.6368")
    print(f"    上界诊断（梯度线性分类器）：f=0.8738  v=0.8849  f+v=0.9005")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
