"""探针：在 Python 里直接模拟「不同突触核形状 + 严格首事件读出」，验证核形状是不是真正的瓶颈。

背景（同一份无梯度闭式解权重，8192 × 10）：

| φ 空间 | 线性读出 | 首事件读出（整数，最优幅度/阈值组合） |
|---|---|---|
| raw 时刻 | 0.8255 | 0.0060 |
| linear (T−f) | 0.8255 | 0.4736 |
| rank 名次 | 0.8284 | 0.1975 |
| exp50 | 0.7533 | 0.6963 |

线性读出 0.82–0.83 说明**权重来源没有问题**：一个无梯度的最小二乘闭式解已经逼近梯度分类器的 0.8505。
但同一份权重交给首事件读出就被打成 0.006–0.47。唯一的例外是 exp50——它在首事件读出下兑现了线性读出的 92%。
原因很直接：**当前神经元的突触响应核是指数衰减**，只有「在指数核空间里解出来的权重」才可能被首事件读出实现。

于是问题变成：把物理核换成**线性衰减**（脉冲响应 A(τ) = 1 − τ/T），首事件读出能不能兑现 raw / linear 空间的 0.82？
本探针用张量直接模拟 LIF（脉冲注入 -> 核响应 -> 膜低通 -> 过阈），比较几种核形状，
避免先改完 CUDA 内核才发现方向无效。模拟只做前向、不训练。

模拟与整数内核的差异只在于浮点/整数取整，趋势判断可靠；第一组（exp200 核 + exp50 权重）用来与真实内核对照校准。
"""
from __future__ import annotations

import argparse
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer

KERNELS = {
    "exp200": lambda rel: torch.exp(-rel / 200.0),
    "exp1024": lambda rel: torch.exp(-rel / 1024.0),
    "linear": lambda rel: (1.0 - rel / 1024.0).clamp(min=0.0),
    "linear2048": lambda rel: (1.0 - rel / 2048.0).clamp(min=0.0),
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="探针：模拟不同突触核形状下的严格首事件读出")
    p.add_argument("--max_train", type=int, default=8192)
    p.add_argument("--max_eval", type=int, default=2000, help="评测样本数（模拟很贵，默认只用 2000）")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--v_th", type=int, default=16)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--t_max", type=int, default=1024)
    p.add_argument("--scale", type=int, nargs="+", default=[16, 24])
    p.add_argument("--ratio", type=float, default=2.0)
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--kernels", nargs="+", default=["exp200", "linear"])
    p.add_argument("--spaces", nargs="+", default=["exp50", "raw", "linear"])
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--seed", type=int, default=2026)
    return p


def build_cfg(args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10,
        t_max=args.t_max, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        freeze_hidden=True, theta_spread=args.theta_spread,
        neuron_model="bio", v_th=args.v_th, tau_ticks=args.tau_ticks,
        tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        v_th_hidden=args.v_th_hidden, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=4, max_pairs=1, transfer_mode="conserved",
        gain_delta=16, gain_max=4, seed=args.seed, device="cuda",
    )


@torch.no_grad()
def hidden_first(trainer: TCCRPTrainer, loader):
    """收集隐藏层首脉冲时刻（CPU）；静默记为 t_max。"""
    fs, ys = [], []
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        _t1, _v1, f1, _n1 = trainer.ext.lif_bio_forward_csr(
            offsets, units, trainer.hidden.weight_t(), trainer.theta_hidden_vec,
            trainer.cfg.v_th, trainer.cfg.tau_ticks, trainer.cfg.tmbr_ticks, trainer.cfg.refract_ticks)
        fs.append(f1.cpu())
        ys.append(labels)
    return torch.cat(fs), torch.cat(ys)


def phi_transform(f: torch.Tensor, mode: str, t_max: int) -> torch.Tensor:
    x = f.float()
    if mode == "raw":
        return x
    if mode == "linear":
        return (t_max - x).clamp(min=0.0)
    if mode.startswith("exp"):
        return torch.exp(-x / float(mode[3:]))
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
def simulate(f: torch.Tensor, w: torch.Tensor, b: torch.Tensor, kernel_name: str,
             v_th: int, tmbr: int, t_max: int) -> torch.Tensor:
    """返回 (B, 10) 的首个过阈时刻（未过阈 = t_max）。f 与 w、b 必须已在同一设备上。"""
    B, H = f.shape
    N = w.shape[0]
    tau = torch.arange(t_max, device=f.device).float()
    rel = tau.view(1, t_max, 1) - f.float().unsqueeze(1)          # (B, T, H): t - f_h
    A = torch.where(rel >= 0, KERNELS[kernel_name](rel.clamp(min=0)), torch.zeros_like(rel))
    g = torch.einsum("bth,oh->bto", A, w.float())                 # (B, T, N)
    del A, rel
    # 常通线是第 0 步的一个脉冲（不是恒定电流），它的贡献按同一个核衰减
    g = g + b.view(1, 1, N) * KERNELS[kernel_name](tau).view(1, t_max, 1)
    V = torch.zeros(B, N, device=f.device)
    fired = torch.zeros(B, N, dtype=torch.bool, device=f.device)
    first = torch.full((B, N), t_max, dtype=torch.int32, device=f.device)
    for t in range(t_max):
        V = V + torch.round((g[:, t] - V) / tmbr)
        now = (V >= v_th) & ~fired
        if now.any():
            first[now] = t
            fired = fired | now
            V = torch.where(fired, torch.zeros_like(V), V)
    return first


@torch.no_grad()
def simulate_batched(f_cpu, w, b, kernel_name, v_th, tmbr, t_max, device, chunk=64):
    """分批做模拟：单批要构造 (chunk, t_max, H) 的中间张量，整集一次做会撑爆内存。"""
    parts = []
    for s in range(0, f_cpu.shape[0], chunk):
        fb = f_cpu[s:s + chunk].to(device)
        parts.append(simulate(fb, w, b, kernel_name, v_th, tmbr, t_max).cpu())
    return torch.cat(parts)


def strict_acc(first: torch.Tensor, labels: torch.Tensor, t_max: int) -> dict:
    pred, decidable, n_win, min_t = TCCRPTrainer.strict_ttfs_predict(first, t_max)
    acc = float(((pred == labels) & decidable).float().mean().item())
    dec = float(decidable.float().mean().item())
    return {"acc": acc, "dec": dec, "inner": acc / max(dec, 1e-9),
            "silent": float((min_t >= t_max).float().mean().item())}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = build_cfg(args)
    trainer = TCCRPTrainer(cfg)
    print("=" * 118)
    print(f"突触核形状模拟探针  T={cfg.t_max}  tmbr={cfg.tmbr_ticks}  评测样本={args.max_eval}  "
          f"结构 784-{cfg.n_hidden}-10（隐藏层冻结）")

    t0 = time.time()
    f_tr, y_tr = hidden_first(trainer, loaders["train"])
    f_te, y_te = hidden_first(trainer, loaders["test"])
    f_te, y_te = f_te[:args.max_eval], y_te[:args.max_eval]
    print(f"特征收集完成（{time.time() - t0:.0f}s）：训练 {tuple(f_tr.shape)}  评测 {tuple(f_te.shape)}")

    weights = {}
    for space in args.spaces:
        q_tr = phi_transform(f_tr, space, cfg.t_max)
        w_core, b, mu, sd = closed_form(q_tr, y_tr, args.ridge)
        q_te = phi_transform(f_te, space, cfg.t_max)
        lin = float(((((q_te - mu) / sd) @ w_core.t() + b).argmax(1) == y_te).float().mean().item())
        weights[space] = (w_core, b)
        print(f"  [线性读出] 权重空间 {space:<8} = {lin:.4f}（无梯度闭式解，同一份权重）")

    print(f"\n[对照] 各核形状 × 各权重空间下的严格 TTFS 首事件读出（模拟）")
    print(f"  {'核':<11} {'权重空间':<9} {'scale':>5} {'v_th':>5} {'严格精度':>9} {'可判率':>8} {'可判内':>8} {'静默':>7}")
    best = (0.0, "", "", 0, 0)
    for kname in args.kernels:
        for space in args.spaces:
            w_core, b = weights[space]
            for sc in args.scale:
                vth = int(round(args.ratio * sc))
                wq = quantize_joint(w_core, b, sc)
                w_t = wq[:, :-1].to(trainer.device)
                bq = wq[:, -1].contiguous().to(trainer.device)
                t1 = time.time()
                first = simulate_batched(f_te, w_t, bq, kname, vth, cfg.tmbr_ticks, cfg.t_max,
                                         trainer.device, args.chunk)
                r = strict_acc(first, y_te, cfg.t_max)
                print(f"  {kname:<11} {space:<9} {sc:>5} {vth:>5} {r['acc']:>9.4f} {r['dec']:>8.4f} "
                      f"{r['inner']:>8.4f} {r['silent']:>7.4f}   ({time.time() - t1:.0f}s)")
                if r["acc"] > best[0]:
                    best = (r["acc"], kname, space, sc, vth)

    print(f"\n  → 最优：核={best[1]} 权重空间={best[2]} scale={best[3]} v_th={best[4]} 严格精度 {best[0]:.4f}")
    print(f"    对照：真实内核（指数衰减）+ 学习权重 = 0.5731；无梯度线性读出上界 = 0.8284")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
