"""尝试：把输出层的输入从「每神经元一个首脉冲时刻」换成**按时间分桶的电导轨迹**，
其余全部保持（守恒整数转移、名次竞争、冻结隐藏层、S1 判决、整数/STA 门级）。

动机
----
§6.33 已证明：守恒整数转移在「每类多神经元」方向上无效（它是 WTA 规则），
而输出层只有 10 个标量时上界仅 0.6301（§6.33.3）。矛盾不在算子的**形态**，
而在它作用的**输入表示太窄**（每神经元 1 个标量）。

本脚本不动算子，只加宽输入：
  隐藏层每个神经元的电导轨迹 v(t) 按 tick 分桶（桶内取均值，保持整数），
  于是输出层看到 256 × n_bucket 条输入线，每条线携带该时段的活动强度。

边界（全部未放宽）
------------------
  * 前向、神经元模型、学习规则、训练超参一律不动；
  * 隐藏层仍随机冻结、守恒零和整数权重；
  * 输入线是**整数计数值**（可用计数器表示），无浮点；
  * 读出权重用守恒最小二乘求解（行和为零）以**先量上界**，再讨论用守恒转移训练。

用法：
    python -m snn_cuda.experiments.wide_input --n_hidden 256 --buckets 64 256
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def build_cfg(args, n_hidden) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=n_hidden, n_out=10, k_per_class=1,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=args.v_th, v_th_hidden=args.v_th_hidden,
        tau_ticks=200, tmbr_ticks=20, refract_ticks=2,
        theta_spread=4, hidden_theta_spread=8, mu_max=4, max_pairs=1,
        freeze_hidden=True, neuron_model="bio", seed=args.seed, device="cuda",
    )


@torch.no_grad()
def collect_wide(trainer, loader, limit, n_bucket):
    """返回 (X, y)：X 形状 (N, n_hidden*n_bucket)，桶内取整数值（均值取整）。"""
    cfg = trainer.cfg
    w_t = trainer.hidden.weight_t()
    xs, ys = [], []
    seen = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        # 隐藏层前向：拿 volt 轨迹（T, B, N）
        _t, volt, _f, _n = trainer.ext.lif_bio_forward_csr(
            offsets, units, w_t, trainer.theta_hidden_vec,
            cfg.v_th_hidden, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
        T, B, N = volt.shape
        per = T // n_bucket
        v = volt[:per * n_bucket].view(per, n_bucket, B, N).float()   # (切,桶,B,N)
        buck = v.mean(dim=1)                                          # (per,B,N) 桶内均值
        buck = torch.round(buck).to(torch.int32)                      # 保持整数
        xs.append(buck.permute(1, 0, 2).reshape(B, per * N).cpu())    # (B, n_bucket*N)
        ys.append(labels.cpu())
        del volt, buck, v
        seen += counts.shape[0]
        if seen >= limit:
            break
    def cut(x):
        return torch.cat(x)[:limit]
    return cut(xs), cut(ys)


def _prep(Xtr, Xte, scheme):
    """两种归一化：per_col（逐线）与 global（全局同一尺度，保相对幅度）。"""
    Xtr = Xtr.float(); Xte = Xte.float()
    if scheme == "global":
        mu = Xtr.mean(); sd = Xtr.std().clamp(min=1e-6)
        return (Xtr - mu) / sd, (Xte - mu) / sd, mu, sd
    mu = Xtr.mean(0, keepdim=True); sd = Xtr.std(0, keepdim=True).clamp(min=1e-6)
    return (Xtr - mu) / sd, (Xte - mu) / sd, mu, sd


def fit_readout(A, ytr, lam, conserved):
    """conserved=True：行中心化且无截距 ⇒ Wᵀ·1 = 0；否则带截距的自由最小二乘。"""
    Y = torch.nn.functional.one_hot(ytr.long(), 10).float()
    if conserved:
        A = A - A.mean(dim=1, keepdim=True)
        return torch.linalg.solve(A.t() @ A + lam * torch.eye(A.shape[1], device=A.device),
                                  A.t() @ Y)
    A1 = torch.cat([A, torch.ones(A.shape[0], 1, device=A.device)], 1)
    return torch.linalg.solve(A1.t() @ A1 + lam * torch.eye(A1.shape[1], device=A1.device),
                              A1.t() @ Y)


def apply_readout(A, W, conserved):
    if conserved:
        A = A - A.mean(dim=1, keepdim=True)
        return A @ W
    return torch.cat([A, torch.ones(A.shape[0], 1, device=A.device)], 1) @ W


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="宽输入（电导轨迹分桶）实验")
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--buckets", type=int, nargs="+", default=[64, 256])
    p.add_argument("--max_train", type=int, default=59000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args(argv)

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=60000, seed=1701)
    cfg = build_cfg(args, args.n_hidden)
    trainer = TCCRPTrainer(cfg)

    rows = []
    for nb in args.buckets:
        t0 = time.time()
        X_tr, y_tr = collect_wide(trainer, loaders["train"], args.max_train, nb)
        X_te, y_te = collect_wide(trainer, loaders["test"], args.max_test, nb)
        dim = X_tr.shape[1]
        print(f"\n桶数={nb}  输入线={dim}  训练{tuple(X_tr.shape)} 测试{tuple(X_te.shape)}  "
              f"({time.time()-t0:.0f}s 收集)", flush=True)
        print(f"  {'归一化':<10}{'读出':<12}{'训练':<10}{'测试':<10}", flush=True)
        for scheme in ("per_col", "global"):
            A_tr, A_te, mu, sd = _prep(X_tr, X_te, scheme)
            for conserved in (True, False):
                # 用一部分数据定 lam，主报 lam=1e-2
                for lam in (1e-2, 1e-1):
                    W = fit_readout(A_tr, y_tr, lam, conserved)
                    tr_acc = float((apply_readout(A_tr, W, conserved).argmax(1) == y_tr)
                                   .float().mean())
                    te_acc = float((apply_readout(A_te, W, conserved).argmax(1) == y_te)
                                   .float().mean())
                    name = "守恒零和" if conserved else "自由(带截距)"
                    rows.append({"buckets": nb, "dim": dim, "scheme": scheme,
                                 "conserved": conserved, "lam": lam,
                                 "train": tr_acc, "test": te_acc})
                    print(f"  {scheme:<10}{name:<12}(λ={lam:g}) 训练={tr_acc:.4f}  测试={te_acc:.4f}",
                          flush=True)
        print(f"  → 收集+拟合共 {time.time()-t0:.0f}s", flush=True)

    out = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "runs", "agg_iter", "wide_input.json"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)
    print(f"写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
