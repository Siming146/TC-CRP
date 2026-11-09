"""诊断探针：定位「严格 TTFS 可判内准确率约 0.70」这个瓶颈究竟在特征侧还是读出侧。

背景：基线（8192 × 10、mu_max=4、冻结隐藏层）的严格 TTFS 精度是 0.5441，并列率 0.216、静默率 0.207。
由于静默样本的 10 个输出神经元全部停在 t_max，必然被判为「并列」，所以
    不可判率 = 并列率 = 0.216（静默 0.207 是它的子集）
    可判内准确率 = 0.5441 / (1 - 0.216) = 0.694
即真正的瓶颈是判别力（0.694）与静默率（0.207），而不是此前以为的「可判内 0.943 已经够用」。

本脚本回答两个问题：
  Q1 隐藏层「首脉冲时刻」这个特征本身能支撑多高的线性可分性？
     做法：把 256 维首脉冲时刻当作固定特征，用一个普通线性分类器做上界诊断。
     注意这只是**诊断**——本方法禁止梯度，这里用梯度只是为了量出特征里有多少信息。
       * 若显著高于 0.70，说明信息在特征里，缺的是无梯度的读出规则；
       * 若也只有 0.70 上下，说明随机隐藏特征本身不够，必须更换特征来源（例如卷积）。
  Q2 「静默」样本里还有没有可救的信息？
     做法：保持训练好的权重不变，只在评测时降低输出层阈值，看原本静默的样本是否判对。

口径与规模都会打印出来，便于在文档里诚实标注。
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="诊断探针：严格 TTFS 的瓶颈在特征侧还是读出侧")
    p.add_argument("--max_train", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--max_pairs", type=int, default=1)
    p.add_argument("--v_th", type=int, default=16)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8,
                   help="隐藏层逐神经元阈值抖动；run_tccrp 的 CLI 默认值就是 8，探针必须对齐否则特征不同")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--diag_thetas", type=int, nargs="+", default=[16, 12, 8, 6, 4])
    p.add_argument("--lin_epochs", type=int, default=60)
    p.add_argument("--limit_eval", type=int, default=0, help="限制评测样本数（0 = 全部）")
    return p


def build_cfg(args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        freeze_hidden=True, theta_spread=args.theta_spread,
        neuron_model="bio", v_th=args.v_th, tau_ticks=args.tau_ticks,
        tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        v_th_hidden=args.v_th_hidden, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=args.mu_max, max_pairs=args.max_pairs, transfer_mode="conserved",
        gain_delta=16, gain_max=4, seed=args.seed, device="cuda",
    )


@torch.no_grad()
def collect(trainer: TCCRPTrainer, loader, thetas: list, limit: int = 0):
    """一次隐藏层前向 + 多组输出层阈值前向，收集 per-sample 首脉冲时刻。"""
    cfg = trainer.cfg
    labels_all, first_h_all, peak_h_all = [], [], []
    out = {int(t): [] for t in thetas}
    seen = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        t1, v1, f1, _n1 = trainer.ext.lif_bio_forward_csr(
            offsets, units, trainer.hidden.weight_t(), trainer.theta_hidden_vec,
            cfg.v_th, cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
        labels_all.append(labels.cpu())
        first_h_all.append(f1.cpu())
        peak_h_all.append(v1.amax(dim=0).cpu())
        for th in thetas:
            _t2, _v2, f2, _n2 = trainer.ext.lif_bio_forward_dense(
                t1, trainer.output.weight_t(), None, int(th),
                cfg.tau_ticks, cfg.tmbr_ticks, cfg.refract_ticks)
            out[int(th)].append(f2.cpu())
        seen += labels.shape[0]
        if limit and seen >= limit:
            break
    labels = torch.cat(labels_all)
    first_h = torch.cat(first_h_all)
    peak_h = torch.cat(peak_h_all)
    outs = {th: torch.cat(v) for th, v in out.items()}
    if limit:
        labels, first_h, peak_h = labels[:limit], first_h[:limit], peak_h[:limit]
        outs = {th: v[:limit] for th, v in outs.items()}
    return labels, first_h, peak_h, outs


def fit_linear(Xtr, ytr, Xte, yte, epochs: int, seed: int = 2026) -> float:
    """诊断用线性分类器上界：本方法禁止梯度，这里只为量出特征里的信息量。"""
    torch.manual_seed(seed)
    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, keepdim=True).clamp(min=1e-6)
    Xtr = ((Xtr - mu) / sd).cuda()
    Xte = ((Xte - mu) / sd).cuda()
    ytr, yte = ytr.cuda(), yte.cuda()
    model = nn.Linear(Xtr.shape[1], 10).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    n = Xtr.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=Xtr.device)
        for i in range(0, n, 2048):
            idx = perm[i:i + 2048]
            opt.zero_grad()
            lossf(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
    with torch.no_grad():
        return float((model(Xte).argmax(1) == yte).float().mean().item())


def summarize(first: torch.Tensor, labels: torch.Tensor, t_max: int, tag: str) -> dict:
    """严格 TTFS 口径：可判 = 唯一最早且 t < T；不可判 = 并列（含静默）。"""
    pred, decidable, n_win, min_t = TCCRPTrainer.strict_ttfs_predict(first, t_max)
    n = labels.shape[0]
    silent = float((min_t >= t_max).float().mean().item())
    tie = float((n_win > 1).float().mean().item())
    tie_nonsilent = float(((n_win > 1) & (min_t < t_max)).float().mean().item())
    acc = float(((pred == labels) & decidable).float().mean().item())
    dec_rate = 1.0 - tie
    print(f"  [{tag}] 严格精度={acc:.4f} 可判率={dec_rate:.4f} 可判内={acc / max(dec_rate, 1e-9):.4f} "
          f"静默={silent:.4f} 并列(含静默)={tie:.4f} 非静默并列={tie_nonsilent:.4f}")
    return {"acc": acc, "dec_rate": dec_rate, "inner": acc / max(dec_rate, 1e-9),
            "silent": silent, "tie": tie, "tie_nonsilent": tie_nonsilent}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = build_cfg(args)
    trainer = TCCRPTrainer(cfg)
    print("=" * 110)
    print(f"诊断探针  训练规模={args.max_train}  轮数={args.epochs}  结构 784-{cfg.n_hidden}-10  "
          f"mu_max={cfg.mu_max}  v_th={cfg.v_th}/{cfg.v_th_hidden}  theta_spread={cfg.theta_spread}  种子={cfg.seed}")

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        trainer.train_epoch(loaders["train"])
        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"  训练进行中 {epoch}/{args.epochs}（{time.time() - t0:.0f}s）")
    print(f"训练结束（{time.time() - t0:.0f}s）")

    # ---- 基准：训练配置自带的逐神经元阈值（theta_spread 版）----
    thetas = args.diag_thetas
    print("\n[基准] 用训练配置的逐神经元阈值复现严格 TTFS 口径")
    lab, fh, ph, outs = collect(trainer, loaders["test"], thetas, args.limit_eval)
    t0 = time.time()
    with torch.no_grad():
        base_first = []
        for counts, labels in loaders["test"]:
            counts = counts.to(trainer.device, non_blocking=True)
            offsets, units, _ = trainer.encode(counts)
            fwd = trainer.forward(offsets, units)
            base_first.append(fwd["first_output"].cpu())
    base_first = torch.cat(base_first)
    if args.limit_eval:
        base_first = base_first[:args.limit_eval]
    base = summarize(base_first, lab, cfg.t_max, "训练配置")
    silent_mask = base_first.min(dim=1).values >= cfg.t_max
    print(f"  （基准前向耗时 {time.time() - t0:.0f}s；该子集样本数 = {int(silent_mask.sum())}）")

    # ---- Q2：静默子集在不同输出层阈值下的可判性 ----
    print("\n[Q2] 保持权重不变，只改评测时的输出层阈值：看原本静默的样本有没有可救的信息")
    print(f"  {'阈值':>5} {'整体严格精度':>12} {'可判率':>8} {'可判内':>8} {'静默子集上准确率':>16} {'静默子集可判率':>14}")
    for th in thetas:
        row = summarize(outs[th], lab, cfg.t_max, f"v_th={th}")
        pred, dec, n_win, min_t = TCCRPTrainer.strict_ttfs_predict(outs[th], cfg.t_max)
        correct = (pred == lab) & dec
        a_s = float(correct[silent_mask].float().mean().item()) if silent_mask.any() else 0.0
        d_s = float(dec[silent_mask].float().mean().item()) if silent_mask.any() else 0.0
        print(f"  {'':>5} {'':>12} {'':>8} {'':>8} {a_s:>16.4f} {d_s:>14.4f}")

    # ---- Q1：隐藏层首脉冲特征的线性可分性上界 ----
    print("\n[Q1] 隐藏层「首脉冲时刻」特征的线性可分性上界（诊断用梯度，非本方法）")
    lab_tr, fh_tr, ph_tr, outs_tr = collect(trainer, loaders["train"], [int(cfg.v_th)], 0)
    print(f"  训练特征 {tuple(fh_tr.shape)}，测试特征 {tuple(fh.shape)}")
    scale = float(cfg.t_max)
    acc_f = fit_linear(fh_tr.float() / scale, lab_tr, fh.float() / scale, lab, args.lin_epochs)
    print(f"  [Q1a] 仅用首脉冲时刻      测试准确率 = {acc_f:.4f}")
    acc_p = fit_linear(ph_tr.float(), lab_tr, ph.float(), lab, args.lin_epochs)
    print(f"  [Q1b] 仅用隐藏层峰值电位  测试准确率 = {acc_p:.4f}")
    acc_b = fit_linear(torch.cat([fh_tr.float() / scale, ph_tr.float()], 1), lab_tr,
                       torch.cat([fh.float() / scale, ph.float()], 1), lab, args.lin_epochs)
    print(f"  [Q1c] 首脉冲时刻 + 峰值   测试准确率 = {acc_b:.4f}")
    print(f"\n  对照：本方法的严格 TTFS 可判内准确率 = {base['inner']:.4f}（可判率 {base['dec_rate']:.4f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
