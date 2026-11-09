"""补测：把闭式统计读出的浮点权重整数化，并把守恒约束加回去，量出「保住整数与守恒」要付多少精度。

背景：达标方案（`probe_closed_form_readout.py`，全量 0.9478）里
  * 隐藏层权重是 int32、每行零和（守恒）、随机冻结 —— 这部分没变；
  * **输出层读出权重是 float32、没有量化、也没有任何守恒约束，判决是浮点 argmax** —— 这部分变了。
也就是说：换掉读出换来了精度，但把「整数」与「守恒」两条主张让掉了。本脚本回答两个问题：
  1. 把读出权重整数化（int8 / int16 / int32）之后，精度掉多少？
  2. 再把守恒约束（常通线与权重一起构成零和行）加回去，又掉多少？
全程仍然不使用梯度：整数化是四舍五入，守恒化是一次最小二乘投影。
"""
from __future__ import annotations

import argparse
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="补测：读出权重的整数化与守恒化代价")
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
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


@torch.no_grad()
def collect(trainer: TCCRPTrainer, loader):
    cfg = trainer.cfg
    fs, vs, gs, ys = [], [], [], []
    w_t = trainer.hidden.weight_t()
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        _t1, v1, f1, _n1 = trainer.ext.lif_bio_forward_csr(
            offsets, units, w_t, trainer.theta_hidden_vec,
            cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
        _t0, g1, _f0, _n0 = trainer.ext.lif_bio_forward_csr(
            offsets, units, w_t, None, 10 ** 6, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
        fs.append(f1.float().cpu())
        vs.append(v1.amax(dim=0).float().cpu())
        gs.append(g1.amax(dim=0).float().cpu())
        ys.append(labels)
    X = torch.cat([torch.cat(fs, 0), torch.cat(vs, 0), torch.cat(gs, 0)], dim=1)  # 每路 (N,H) 沿行拼
    return X, torch.cat(ys)


@torch.no_grad()
def closed_form(X_tr, y_tr, ridge, n_out=10):
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp(min=1e-6)
    X = (X_tr - mu) / sd
    X = torch.cat([X, torch.ones(X.shape[0], 1)], dim=1)
    Y = torch.nn.functional.one_hot(y_tr.long(), n_out).float()
    W = torch.linalg.solve(X.t() @ X + ridge * torch.eye(X.shape[1]), X.t() @ Y)
    return W, mu, sd


def acc_from_scores(scores, y_te) -> float:
    return float((scores.argmax(1) == y_te).float().mean().item())


def conservative_project(W, b):
    """把 (W, b) 投影到「常通线 + 权重构成零和行」的约束面上：总和不分摊到 D+1 个分量。"""
    s = W.sum(dim=0) + b
    n = W.shape[0] + 1
    return W - (s / n).unsqueeze(0), b - s / n


def weighted_project(W, b, inv_var):
    """按每条输入线的自然尺度加权的最小二乘投影：波动大的特征少调整。

    均匀投影（法向量全为 1）在 f(1–1024)、v(0–15)、g(0–108) 这种尺度差异极大的特征上会狠狠惩罚
    小尺度分量——实测直接把精度打到 0.0982。按各线的方差分摊约束才是「公平」的守恒化。
    """
    Z = inv_var.sum() + 1.0
    s = W.sum(dim=0) + b
    return W - (s / Z).unsqueeze(0) * inv_var.unsqueeze(1), b - s / Z


def quantize(W, b, levels: int):
    """全局统一尺度量化。判决是类间 argmax，逐类各自缩放会破坏类间的相对尺度，必须用同一个比例。"""
    m = torch.maximum(W.abs().max(), b.abs().max()).clamp(min=1e-12)
    return torch.round(W / m * levels), torch.round(b / m * levels)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = build_cfg(args)
    trainer = TCCRPTrainer(cfg)
    print("=" * 118)
    print(f"整数化 / 守恒化代价补测  规模={args.max_train}  结构 784-{cfg.n_hidden}-10"
          f"（隐藏层权重 int32、每行零和、随机冻结）")

    t0 = time.time()
    X_tr, y_tr = collect(trainer, loaders["train"])
    X_te, y_te = collect(trainer, loaders["test"])
    print(f"特征收集完成（{time.time() - t0:.0f}s）：{tuple(X_tr.shape)}，范围 "
          f"f[{float(X_tr[:, :cfg.n_hidden].min()):.0f},{float(X_tr[:, :cfg.n_hidden].max()):.0f}] "
          f"v[{float(X_tr[:, cfg.n_hidden:2 * cfg.n_hidden].min()):.0f},"
          f"{float(X_tr[:, cfg.n_hidden:2 * cfg.n_hidden].max()):.0f}] "
          f"g[{float(X_tr[:, 2 * cfg.n_hidden:].min()):.0f},{float(X_tr[:, 2 * cfg.n_hidden:].max()):.0f}]")

    W, mu, sd = closed_form(X_tr, y_tr, args.ridge)
    # 把标准化吸收回原始特征空间：argmax( ((x-mu)/sd) @ W[:-1] + W[-1] )
    #                                 = argmax( x @ (W[:-1]/sd) + (W[-1] - (mu/sd) @ W[:-1]) )
    Wraw = (W[:-1] / sd.t()).contiguous()
    braw = (W[-1] - ((mu / sd) @ W[:-1]).squeeze(0)).contiguous()

    base = acc_from_scores(X_te @ Wraw + braw, y_te)
    print(f"\n[0] 浮点读出（原始特征空间变换后的等价形式）      测试精度 = {base:.4f}")

    print(f"\n[1] 只做整数化（保留浮点截距，不守恒）")
    for lv in (127, 32767, 2147483647):
        Wq, bq = quantize(Wraw, braw, lv)
        acc = acc_from_scores(X_te @ Wq + bq, y_te)
        print(f"    幅度上限 {lv:>10}（{'int8' if lv == 127 else 'int16' if lv == 32767 else 'int32'}）"
              f"  测试精度 = {acc:.4f}   最大 |w| = {int(Wq.abs().max())}")

    print(f"\n[2] 整数化 + 守恒化（常通线与权重构成零和行）")
    inv_var = 1.0 / (sd.squeeze(0) ** 2)          # 每条输入线的自然尺度
    for pname, (Wc, bc) in (("均匀投影", conservative_project(Wraw, braw)),
                            ("尺度加权投影", weighted_project(Wraw, braw, inv_var))):
        s_after = float((Wc.sum(0) + bc).abs().max())
        acc_f = acc_from_scores(X_te @ Wc + bc, y_te)
        print(f"    [{pname}] 守恒投影（仍浮点） 测试精度 = {acc_f:.4f}  行和最大偏离 = {s_after:.2e}")
        for lv in (32767, 2147483647):
            Wq, bq = quantize(Wc, bc, lv)
            acc = acc_from_scores(X_te @ Wq + bq, y_te)
            s_q = int((Wq.sum(0) + bq).abs().max())
            print(f"        幅度上限 {lv:>10}  精度 = {acc:.4f}  整数行和最大偏离 = {s_q}")

    print(f"\n对照：严格 TTFS 首事件读出最好 0.6946；学习 40 轮 0.6368")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
