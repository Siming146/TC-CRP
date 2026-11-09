"""探针：闭式统计解 + 整数首事件读出，沿「幅度 = 阈值 / 2」这条对角线推进，
并同时量出**同一份权重的线性读出准确率**，用来把「权重质量」与「读出损失」分开。

上一版的发现：
  * 权重的量化幅度与输出层阈值必须配套——最优组合沿 (scale, v_th) =
    (8,16) → (12,24) → (16,32) → (24,48) 这条对角线移动，可判率一路升到 0.9932；
  * 但可判内始终卡在 0.70 上下，而同一个隐藏层上梯度线性分类器有 0.8505。

本节回答这 0.15 去哪了：把**同一份闭式解权重**分别用
  (a) 线性读出 argmax_k(w_k·φ + b_k)，和
  (b) 严格 TTFS 首事件读出（整数权重 + 常通偏置线 + LIF）
评测。若 (a) 明显高于 (b)，差距在读出；若两者都只有 0.70，差距在权重来源或核变换。
全程无梯度：闭式解是矩阵运算，量化是四舍五入，判决是首事件。
"""
from __future__ import annotations

import argparse
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="探针：闭式解 + 首事件读出，对角线扫描 + 线性读出对照")
    p.add_argument("--max_train", type=int, default=8192)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--v_th", type=int, default=16, help="构造 thetas 时的基准阈值（抖动保留）")
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--scale", type=int, nargs="+", default=[8, 12, 16, 24, 32, 48])
    p.add_argument("--ratio", type=float, default=2.0, help="v_th = ratio * scale（对角线）")
    p.add_argument("--phi", nargs="+", default=["raw", "linear", "exp50", "rank"])
    p.add_argument("--ridge", type=float, default=1e-3)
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
        mu_max=4, max_pairs=1, transfer_mode="conserved",
        gain_delta=16, gain_max=4, seed=args.seed, device="cuda",
    )


def append_bias_line(tape: torch.Tensor) -> torch.Tensor:
    one = torch.zeros((tape.shape[0], tape.shape[1], 1), dtype=tape.dtype, device=tape.device)
    one[0] = 1
    return torch.cat([tape, one], dim=2)


def phi_transform(f: torch.Tensor, mode: str, t_max: int) -> torch.Tensor:
    x = f.float()
    if mode == "linear":
        return (t_max - x).clamp(min=0.0)
    if mode == "raw":
        return x
    if mode.startswith("exp"):
        return torch.exp(-x / float(mode[3:]))
    if mode == "step":
        return (x < t_max // 2).float()
    if mode == "rank":
        r = x.argsort(dim=1).argsort(dim=1).float()
        return 1.0 - r / max(1, x.shape[1])
    raise ValueError(f"未知的 φ：{mode}")


@torch.no_grad()
def hidden_forward(trainer: TCCRPTrainer, counts: torch.Tensor):
    cfg = trainer.cfg
    offsets, units, _ = trainer.encode(counts)
    return trainer.ext.lif_bio_forward_csr(
        offsets, units, trainer.hidden.weight_t(), trainer.theta_hidden_vec,
        cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)


@torch.no_grad()
def collect_features(trainer: TCCRPTrainer, loader):
    fs, ys = [], []
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        _t1, _v1, f1, _n1 = hidden_forward(trainer, counts)
        fs.append(f1.float().cpu())
        ys.append(labels)
    return torch.cat(fs), torch.cat(ys)


@torch.no_grad()
def eval_first_spike(trainer: TCCRPTrainer, loader, w_t, thetas) -> dict:
    cfg = trainer.cfg
    correct = dec = total = silent = tie = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        t1, _v1, _f1, _n1 = hidden_forward(trainer, counts)
        t1 = append_bias_line(t1)
        _t2, _v2, f2, _n2 = trainer.ext.lif_bio_forward_dense(
            t1, w_t, thetas, cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
        pred, decidable, n_win, min_t = TCCRPTrainer.strict_ttfs_predict(f2.cpu(), cfg.t_max)
        lab = labels.cpu()
        total += lab.shape[0]
        correct += int(((pred == lab) & decidable).sum().item())
        dec += int(decidable.sum().item())
        silent += int((min_t >= cfg.t_max).sum().item())
        tie += int((n_win > 1).sum().item())
    n = max(1, total)
    return {"acc": correct / n, "dec_rate": dec / n, "inner": correct / max(1, dec),
            "silent": silent / n, "tie": tie / n}


@torch.no_grad()
def closed_form(X_tr: torch.Tensor, y_tr: torch.Tensor, ridge: float):
    """最小二乘分类闭式解；X 末尾拼一列 1，对应常通偏置线。"""
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp(min=1e-6)
    X = (X_tr - mu) / sd
    X = torch.cat([X, torch.ones(X.shape[0], 1)], dim=1)
    Y = torch.nn.functional.one_hot(y_tr.long(), 10).float()
    D = X.shape[1]
    W = torch.linalg.solve(X.t() @ X + ridge * torch.eye(D), X.t() @ Y)
    return W[:-1].t().contiguous().detach(), W[-1].contiguous().detach(), mu, sd


def quantize_joint(w_core: torch.Tensor, b: torch.Tensor, scale: int) -> torch.Tensor:
    m = torch.maximum(w_core.abs().max(), b.abs().max()).clamp(min=1e-9)
    wq = torch.round(w_core / m * scale).to(torch.int32)
    bq = torch.round(b / m * scale).to(torch.int32).unsqueeze(1)
    return torch.cat([wq, bq], dim=1)


def make_thetas(vec, base_v_th: int, v_th: int):
    if vec is None:
        return None
    return (v_th + (vec - base_v_th)).clamp(min=1).to(torch.int32)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = build_cfg(args)
    trainer = TCCRPTrainer(cfg)
    print("=" * 128)
    print(f"闭式解对角线探针  规模={args.max_train}  结构 784-{cfg.n_hidden}-10（隐藏层冻结）  "
          f"ridge={args.ridge:g}  v_th = {args.ratio:g} × scale  种子={cfg.seed}")

    t0 = time.time()
    f_tr, y_tr = collect_features(trainer, loaders["train"])
    f_te, y_te = collect_features(trainer, loaders["test"])
    print(f"特征收集完成（{time.time() - t0:.0f}s）：训练 {tuple(f_tr.shape)}  测试 {tuple(f_te.shape)}")

    print("\n[第一步] 同一份闭式解权重的两种读出（线性 vs 首事件）")
    print(f"  {'φ':<8} {'线性读出':>10} {'首事件(scale,v_th)':>22} {'首事件精度':>11} {'可判率':>8} {'可判内':>8}")
    best = (0.0, "", 0, 0, 0.0)
    for mode in args.phi:
        q_tr = phi_transform(f_tr, mode, cfg.t_max)
        q_te = phi_transform(f_te, mode, cfg.t_max)
        w_core, b, mu, sd = closed_form(q_tr, y_tr, args.ridge)
        # (a) 线性读出：直接 argmax(w·φ + b)，用的是同一份（未量化的）权重
        # 注意：w_core 是在 z-score 标准化空间里解出来的，套到测试特征上必须用同一组 mu/sd
        lin = float(((((q_te - mu) / sd) @ w_core.t() + b).argmax(1) == y_te).float().mean().item())
        # 另给一个纯类中心的线性读出作参照
        print(f"  {mode:<8} {lin:>10.4f}", end="")
        first_report = False
        for sc in args.scale:
            vth = int(round(args.ratio * sc))
            w_t = quantize_joint(w_core, b, sc).t().contiguous().to(trainer.device)
            r = eval_first_spike(trainer, loaders["test"], w_t, make_thetas(trainer.theta_output_vec, cfg.v_th, vth))
            label = f"({sc},{vth})"
            if not first_report:
                print(f" {label:>22} {r['acc']:>11.4f} {r['dec_rate']:>8.4f} {r['inner']:>8.4f}")
                first_report = True
            else:
                print(f"  {'':<8} {'':>10} {label:>22} {r['acc']:>11.4f} {r['dec_rate']:>8.4f} {r['inner']:>8.4f}")
            if r["acc"] > best[0]:
                best = (r["acc"], mode, sc, vth, lin)

    print(f"\n  → 全局最优（对角线）：φ={best[1]} scale={best[2]} v_th={best[3]} "
          f"首事件精度 {best[0]:.4f}（同权重的线性读出 {best[4]:.4f}）")
    print(f"    对照：学习 40 轮的守恒权重在 8192 档 = 0.5731；梯度线性分类器（上界诊断）= 0.8505")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
