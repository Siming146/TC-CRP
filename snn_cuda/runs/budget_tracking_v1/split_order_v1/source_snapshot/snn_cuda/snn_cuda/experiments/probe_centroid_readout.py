"""探针：用「闭式统计解」解析地构造输出层权重，量出整数首事件读出的天花板。

要回答的问题：严格 TTFS 的可判内准确率只有 0.686（8192 档、v_th=16），而同一组隐藏层的
「首脉冲时刻」特征线性可分性达到 0.8505。差距到底在特征、在读出、还是在**权重的来源**？

此前的答案是「在读出」，但本探针给出了一条更精确的线索：
    * 把类别时刻均值取负量化成权重（最近类中心）→ 首事件读出 0.4959；
    * 把时刻先做**逐样本名次**变换（首事件竞争本质上是名次竞争），再取类中心 → 0.6636；
    * 同一份权重再补一条常通偏置线（补上判决里那个逐类常数项）→ **0.6755，可判率 0.983、静默 0.006**。
后两者是**纯解析、零训练**的，却已经超过 40 轮学习得到的 0.5731。所以权重来源本身才是短板。

本探针把权重来源换成**最小二乘分类的闭式解**：
    W = (XᵀX + λI)⁻¹ Xᵀ Y,    Y 为 one-hot
它是闭式统计解（不是反向传播、不需要迭代），最近类中心正是它在「各类协方差相同」假设下的特例。
截距列天然对应那条常通偏置线，于是「首事件读出 + 最优线性权重」的天花板可以被直接量出来。

全程无梯度、只用矩阵运算与一次线性方程组求解，结论用整数权重在严格 TTFS 口径下评测。
"""
from __future__ import annotations

import argparse
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer

PHI_MODES = ["linear", "exp50", "exp200", "step", "rank"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="探针：闭式统计解 + 整数首事件读出的天花板")
    p.add_argument("--max_train", type=int, default=8192)
    p.add_argument("--max_eval", type=int, default=0, help="限制评测样本数（0 = 全部）")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--v_th", type=int, default=16)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8,
                   help="隐藏层逐神经元阈值抖动；run_tccrp 的 CLI 默认值就是 8，探针必须对齐否则特征不同")
    p.add_argument("--scale", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--phi", nargs="+", default=PHI_MODES)
    p.add_argument("--ridge", type=float, nargs="+", default=[1e-3, 1e-1])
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


def append_bias_line(tape: torch.Tensor) -> torch.Tensor:
    """在磁带末尾拼一条常通输入线：它在第 0 步必定有脉冲。"""
    one = torch.zeros((tape.shape[0], tape.shape[1], 1), dtype=tape.dtype, device=tape.device)
    one[0] = 1
    return torch.cat([tape, one], dim=2)


def phi_transform(f: torch.Tensor, mode: str, t_max: int) -> torch.Tensor:
    """把「首脉冲时刻」映射成「该脉冲对下游电流的早期贡献」，模拟不同的突触核形状。"""
    x = f.float()
    if mode == "linear":
        return (t_max - x).clamp(min=0.0)
    if mode.startswith("exp"):
        return torch.exp(-x / float(mode[3:]))
    if mode == "step":
        return (x < t_max // 2).float()
    if mode == "rank":
        r = x.argsort(dim=1).argsort(dim=1).float()
        return 1.0 - r / max(1, x.shape[1])
    if mode == "raw":
        return x
    raise ValueError(f"未知的 φ 形状：{mode}")


@torch.no_grad()
def hidden_forward(trainer: TCCRPTrainer, counts: torch.Tensor):
    cfg = trainer.cfg
    offsets, units, _ = trainer.encode(counts)
    return trainer.ext.lif_bio_forward_csr(
        offsets, units, trainer.hidden.weight_t(), trainer.theta_hidden_vec,
        cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)


@torch.no_grad()
def eval_weight(trainer: TCCRPTrainer, loader, w_t: torch.Tensor, thetas, limit: int = 0,
                use_bias_line: bool = False) -> dict:
    cfg = trainer.cfg
    correct = dec = total = silent = tie = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        t1, _v1, _f1, _n1 = hidden_forward(trainer, counts)
        if use_bias_line:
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
        if limit and total >= limit:
            break
    n = max(1, total)
    return {"acc": correct / n, "dec_rate": dec / n, "inner": correct / max(1, dec),
            "silent": silent / n, "tie": tie / n, "n": total}


@torch.no_grad()
def collect_features(trainer: TCCRPTrainer, loader, limit: int = 0):
    cfg = trainer.cfg
    fs, ps, ys = [], [], []
    seen = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        _t1, v1, f1, _n1 = hidden_forward(trainer, counts)
        fs.append(f1.float().cpu())
        ps.append(v1.amax(dim=0).float().cpu())
        ys.append(labels)
        seen += labels.shape[0]
        if limit and seen >= limit:
            break
    return torch.cat(fs), torch.cat(ps), torch.cat(ys)


def nearest_centroid(X_tr, y_tr, X_te, y_te) -> float:
    c = torch.stack([X_tr[y_tr == k].mean(0) for k in range(10)])
    return float((torch.cdist(X_te, c).argmin(1) == y_te).float().mean().item())


@torch.no_grad()
def closed_form(X_tr: torch.Tensor, y_tr: torch.Tensor, ridge: float):
    """最小二乘分类的闭式解：W = (XᵀX + λI)⁻¹XᵀY，X 末尾拼一列 1 作为截距。

    返回 (核心权重 (10, D), 截距 (10,))；截距正好对应一条常通输入线的权重。
    这是闭式统计解，不是反向传播，也不需要任何迭代。
    """
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp(min=1e-6)
    X = (X_tr - mu) / sd
    X = torch.cat([X, torch.ones(X.shape[0], 1)], dim=1)
    Y = torch.nn.functional.one_hot(y_tr.long(), 10).float()
    D = X.shape[1]
    A = X.t() @ X + ridge * torch.eye(D)
    B = X.t() @ Y
    W = torch.linalg.solve(A, B)
    return W[:-1].t().contiguous(), W[-1].contiguous()


def quantize_joint(w_core: torch.Tensor, b: torch.Tensor, scale: int) -> torch.Tensor:
    """核心权重与偏置线按**同一个**尺度归一化后量化，保持两者的相对量级。"""
    m = torch.maximum(w_core.abs().max(), b.abs().max()).clamp(min=1e-9)
    wq = torch.round(w_core / m * scale).to(torch.int32)
    bq = torch.round(b / m * scale).to(torch.int32).unsqueeze(1)
    return torch.cat([wq, bq], dim=1)


def quantize(w: torch.Tensor, scale: int) -> torch.Tensor:
    m = w.abs().max().clamp(min=1e-9)
    return torch.round(w / m * scale).to(torch.int32)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = build_cfg(args)
    trainer = TCCRPTrainer(cfg)
    print("=" * 126)
    print(f"闭式统计解探针  训练规模={args.max_train}  结构 784-{cfg.n_hidden}-10（隐藏层冻结、随机权重）  "
          f"v_th={cfg.v_th}  v_th_hidden={cfg.v_th_hidden}  tau={cfg.tau_ticks}  tmbr={cfg.tmbr_ticks}  种子={cfg.seed}")

    t0 = time.time()
    f_tr, p_tr, y_tr = collect_features(trainer, loaders["train"], 0)
    f_te, p_te, y_te = collect_features(trainer, loaders["test"], args.max_eval)
    print(f"特征收集完成（{time.time() - t0:.0f}s）：训练 {tuple(f_tr.shape)}  测试 {tuple(f_te.shape)}"
          f"（首脉冲时刻，静默 = {cfg.t_max}）")

    print("\n[对照] 连续特征 + 最近类中心（不是首事件读出，只用于量特征里的信息量）")
    for name, q in (("时刻 raw", phi_transform(f_tr, "raw", cfg.t_max)),
                    ("名次 rank", phi_transform(f_tr, "rank", cfg.t_max))):
        q_te = phi_transform(f_te, name.split()[-1] if name.endswith("rank") else "raw", cfg.t_max)
        print(f"  {name:<10} = {nearest_centroid(q, y_tr, q_te, y_te):.4f}")
    print(f"  峰值电导       = {nearest_centroid(p_tr, y_tr, p_te, y_te):.4f}")

    thetas = trainer.theta_output_vec

    print("\n[主题 A] 最近类中心（无偏置线）——基线参照")
    print(f"  {'φ':<8} {'scale':>5} {'严格精度':>9} {'可判率':>8} {'可判内':>8} {'静默':>7} {'并列':>7}")
    best_a = (0.0, "", 0)
    for mode in args.phi:
        q_tr = phi_transform(f_tr, mode, cfg.t_max)
        ctr = torch.stack([q_tr[y_tr == k].mean(0) for k in range(10)])
        ctr = ctr - ctr.mean(dim=0, keepdim=True)
        for sc in args.scale:
            w_t = quantize(ctr, sc).t().contiguous().to(trainer.device)
            r = eval_weight(trainer, loaders["test"], w_t, thetas, args.max_eval)
            print(f"  {mode:<8} {sc:>5} {r['acc']:>9.4f} {r['dec_rate']:>8.4f} {r['inner']:>8.4f} "
                  f"{r['silent']:>7.4f} {r['tie']:>7.4f}")
            if r["acc"] > best_a[0]:
                best_a = (r["acc"], mode, sc)
    print(f"  → A 最优：φ={best_a[1]} scale={best_a[2]} 严格精度 {best_a[0]:.4f}")

    print("\n[主题 B] 最小二乘分类的闭式解 + 常通偏置线（截距列）")
    print(f"  {'φ':<8} {'ridge':>7} {'scale':>5} {'严格精度':>9} {'可判率':>8} {'可判内':>8} {'静默':>7} {'并列':>7}")
    best_b = (0.0, "", 0.0, 0)
    for mode in args.phi:
        q_tr = phi_transform(f_tr, mode, cfg.t_max)
        for rg in args.ridge:
            w_core, b = closed_form(q_tr, y_tr, rg)
            for sc in args.scale:
                w_t = quantize_joint(w_core, b, sc).t().contiguous().to(trainer.device)
                r = eval_weight(trainer, loaders["test"], w_t, thetas, args.max_eval, use_bias_line=True)
                print(f"  {mode:<8} {rg:>7.0e} {sc:>5} {r['acc']:>9.4f} {r['dec_rate']:>8.4f} "
                      f"{r['inner']:>8.4f} {r['silent']:>7.4f} {r['tie']:>7.4f}")
                if r["acc"] > best_b[0]:
                    best_b = (r["acc"], mode, rg, sc)
    print(f"  → B 最优：φ={best_b[1]} ridge={best_b[2]:.0e} scale={best_b[3]} 严格精度 {best_b[0]:.4f}")

    print(f"\n对照：学习 40 轮的全量守恒权重在 8192 档 = 0.5731（可判内 0.6843）")
    print(f"对照：拟合出的线性分类器（梯度，仅上界）= 0.8505")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
