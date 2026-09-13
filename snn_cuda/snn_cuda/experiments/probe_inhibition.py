"""检查当前实现的抑制预算，并检验「共享池化抑制」的反事实效果。

起因是一个生物学质疑：真实皮层里抑制性神经元只占少数（GABA 能中间神经元约占两成），
而且它们的作用是增益控制与竞争（池化、归一化），并不承载「负号信息」。
如果我们的实现把抑制预算做到与兴奋相等、幅度还严格对等，那它在生物学上就站不住。

第一部分把现在的账算清：`ConservedIntegerLayer._init_conserved` 采用**配对零和**构造，
每行的列随机两两配对，每对拿 +a 与 −a，于是每个神经元固定拥有 392 条正权重与 392 条负权重。
守恒转移只搬动幅度、不改变符号计数，所以这个 50% 的抑制预算在整个训练过程中被冻结。
这一部分直接读出正/负/零权重计数、每行的兴奋总量与抑制总量。

第二部分检验替代结构。把权重拆成正部 mu_pos = clamp(mu, 0) 与负部，只保留正部作为
兴奋性通路（符合 Dale 原理：一个神经元只释放一种递质），抑制改由**全层共享的池化电流**
提供：

    I_h(t) = e_h(t) - alpha * mean_{h'} e_{h'}(t)

其中 e_h(t) 是仅由正权重产生的兴奋注入。alpha = 0 表示没有抑制，alpha = 1 表示整层
平均活动被完整减掉。这条式子只用到「群体平均」这一个共享量，任何数量的兴奋性神经元
配一个抑制性池化单元就能实现，因此抑制资源可以是少数。

然后对每个 alpha 统计两件事：用 I 的峰值做最近类中心分类的精度，以及 I 峰值非正的
「相对静默」比例。静默率会随 alpha 单调上升，也就是它成为一个**连续可调的旋钮**，
而不再是「亮像素恰好命中私有负权重」这种由 50% 预算锁死的概率事件。

用法：
    bash tests/run_tests.sh snn_cuda/experiments/probe_inhibition.py --epochs 10
    bash tests/run_tests.sh snn_cuda/experiments/probe_inhibition.py --epochs 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def ncc_accuracy(Xtr: torch.Tensor, ytr: torch.Tensor,
                 Xte: torch.Tensor, yte: torch.Tensor, n_cls: int) -> float:
    """最近类中心分类：训练集标准化 -> 取各类均值作为中心 -> 测试集取最近中心。"""
    mu = Xtr.mean(dim=0, keepdim=True)
    sd = Xtr.std(dim=0, keepdim=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    centers = torch.stack([Xtr[ytr == c].mean(dim=0) for c in range(n_cls)])
    pred = torch.cdist(Xte, centers).argmin(dim=1)
    return float((pred == yte).float().mean())


def main() -> int:
    ap = argparse.ArgumentParser(description="抑制预算审计 + 共享池化抑制反事实")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max_train", type=int, default=8192)
    ap.add_argument("--eval_batches", type=int, default=64)
    ap.add_argument("--v_th_hidden", type=int, default=8)
    ap.add_argument("--tau_ticks", type=int, default=200)
    ap.add_argument("--tmbr_ticks", type=int, default=20)
    ap.add_argument("--mu_max", type=int, default=4)
    ap.add_argument("--alphas", default="0,0.25,0.5,0.75,1.0",
                    help="共享抑制强度 alpha 的扫描列表")
    ap.add_argument("--tag", default="probe_inhibition")
    args = ap.parse_args()

    cfg = TCCRPConfig(seed=2026, mu_max=args.mu_max, tau_ticks=args.tau_ticks,
                      v_th=16, v_th_hidden=args.v_th_hidden,
                      tmbr_ticks=args.tmbr_ticks, theta_spread=4, freeze_hidden=True)
    trainer = TCCRPTrainer(cfg)
    loaders = make_image_loaders("mnist", batch_size=128, v_max=255,
                                 max_train=args.max_train, seed=1701)
    dev = trainer.device
    th_h = trainer.theta_hidden_vec

    if args.epochs > 0:
        print(f"先训练 {args.epochs} 轮（训练样本 {args.max_train}，冻结隐藏层={cfg.freeze_hidden}）")
        for ep in range(1, args.epochs + 1):
            st = trainer.train_epoch(loaders["train"])
            print(f"  [epoch {ep:>2}/{args.epochs}] train_acc={st.get('train_acc'):.4f} "
                  f"隐藏静默={st.get('silent_hidden_rate'):.4f}")

    # ---------------- 第一部分：抑制预算审计 ----------------
    mu = trainer.hidden.mu                              # (n_out, n_in) int32
    n_pos = int((mu > 0).sum())
    n_neg = int((mu < 0).sum())
    n_zero = int((mu == 0).sum())
    total = int(mu.numel())
    row_pos = mu.clamp(min=0).sum(dim=1)                # 每行兴奋总量
    row_neg = (-mu.clamp(max=0)).sum(dim=1)             # 每行抑制总量
    row_pos_f = row_pos.float()
    row_neg_f = row_neg.float()
    budget = {
        "n_neurons": int(mu.shape[0]),
        "n_inputs": int(mu.shape[1]),
        "positive_weights": n_pos,
        "negative_weights": n_neg,
        "zero_weights": n_zero,
        "positive_share": round(n_pos / total, 4),
        "negative_share": round(n_neg / total, 4),
        "per_row_positive_count": round(n_pos / mu.shape[0], 1),
        "per_row_negative_count": round(n_neg / mu.shape[0], 1),
        "mean_row_excitatory_sum": round(float(row_pos_f.mean()), 2),
        "mean_row_inhibitory_sum": round(float(row_neg_f.mean()), 2),
        "rows_with_unequal_budget": int((row_pos != row_neg).sum()),
        "mean_abs_positive": round(float(mu[mu > 0].float().abs().mean()), 3),
        "mean_abs_negative": round(float(mu[mu < 0].float().abs().mean()), 3),
    }

    print()
    print("=" * 88)
    print("第一部分：当前实现的抑制预算（配对零和初始化）")
    print(f"  正权重 {n_pos} 条（{budget['positive_share']:.4f}）、"
          f"负权重 {n_neg} 条（{budget['negative_share']:.4f}）、"
          f"零权重 {n_zero} 条（共 {total} 条）")
    print(f"  每个神经元平均 {budget['per_row_positive_count']:.1f} 条兴奋输入、"
          f"{budget['per_row_negative_count']:.1f} 条抑制输入")
    print(f"  每行兴奋总量均值 {budget['mean_row_excitatory_sum']:.2f}，"
          f"抑制总量均值 {budget['mean_row_inhibitory_sum']:.2f}，"
          f"两者不等的行数 {budget['rows_with_unequal_budget']}/{mu.shape[0]}")
    print(f"  正权重平均幅度 {budget['mean_abs_positive']:.3f}，"
          f"负权重平均幅度 {budget['mean_abs_negative']:.3f}")

    # ---------------- 第二部分：前向，取兴奋注入与有符号电导 ----------------
    mu_pos_t = mu.clamp(min=0).t().contiguous()         # (n_in, n_out) 纯兴奋通路
    w_h = trainer.hidden.weight_t()

    def collect(loader, max_batches: int):
        e_list, s_pos_list, s_neg_list, y_list = [], [], [], []
        for bi, (counts, labels) in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            counts = counts.to(dev)
            offs, units, _ = trainer.encode(counts)
            # 纯兴奋通路：只用正权重，膜电位收敛到 e_h(t)
            _t, cur_e, _f, _c = trainer.ext.lif_bio_forward_csr(
                offs, units, mu_pos_t, th_h, 10 ** 6, cfg.tau_ticks,
                cfg.tmbr_ticks, cfg.refract_ticks)
            # 当前的有符号通路：膜电位收敛到 g_h(t) = e_h(t) - n_h(t)
            _t2, cur_s, _f2, _c2 = trainer.ext.lif_bio_forward_csr(
                offs, units, w_h, th_h, 10 ** 6, cfg.tau_ticks,
                cfg.tmbr_ticks, cfg.refract_ticks)
            e_list.append(cur_e.amax(dim=0).float().cpu())
            s_pos_list.append(cur_s.amax(dim=0).float().cpu())
            s_neg_list.append((-cur_s.amin(dim=0)).float().cpu())
            y_list.append(labels.cpu())
            del cur_e, cur_s
        return (torch.cat(e_list), torch.cat(s_pos_list),
                torch.cat(s_neg_list), torch.cat(y_list))

    print("\n抽取训练集特征 ...")
    E_tr, P_tr, N_tr, y_tr = collect(loaders["train"], args.eval_batches)
    print("抽取测试集特征 ...")
    E_te, P_te, N_te, y_te = collect(loaders["test"], args.eval_batches)
    n_cls = cfg.n_out

    # 有符号通路的正负两半有多冗余（若高度负相关，双极性读出就没有新增信息）
    pf = P_te.flatten()
    nf = N_te.flatten()
    corr = float(torch.corrcoef(torch.stack([pf, nf]))[0, 1])

    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    sweep = []
    for alpha in alphas:
        # 共享池化抑制：整层平均兴奋注入被减掉 alpha 份
        F_tr = E_tr - alpha * E_tr.mean(dim=1, keepdim=True)
        F_te = E_te - alpha * E_te.mean(dim=1, keepdim=True)
        acc = ncc_accuracy(F_tr, y_tr, F_te, y_te, n_cls)
        rel_silent = float((F_te <= 0).float().mean())
        sweep.append({"alpha": alpha, "accuracy": round(acc, 4),
                      "relative_silent_rate": round(rel_silent, 4)})
        print(f"[alpha={alpha:.2f}] 最近类中心精度={acc:.4f}  "
              f"相对静默（I 峰值 <= 0）比例={rel_silent:.4f}")

    signed_acc = ncc_accuracy(P_tr, y_tr, P_te, y_te, n_cls)
    results = {
        "config": {"epochs": args.epochs, "v_th_hidden": args.v_th_hidden,
                   "tmbr_ticks": args.tmbr_ticks, "mu_max": args.mu_max,
                   "n_train": int(E_tr.shape[0]), "n_test": int(E_te.shape[0])},
        "inhibition_budget": budget,
        "corr_pos_neg": round(corr, 4),
        "signed_path_accuracy": round(signed_acc, 4),
        "shared_inhibition_sweep": sweep,
    }

    print()
    print("=" * 88)
    print("第二部分：共享池化抑制 I_h = e_h - alpha * mean(e) 的离线效果")
    print(f"  对照：当前有符号通路（只取正半）的精度 = {signed_acc:.4f}")
    print(f"  有符号通路里 pos 与 neg 的相关系数 = {corr:.4f}"
          f"（越接近 -1 说明两半越冗余，双极性读出没有新增信息）")
    print("-" * 88)
    print(f"{'alpha':>6}{'最近类中心精度':>16}{'相对静默比例':>16}")
    for r in sweep:
        print(f"{r['alpha']:>6.2f}{r['accuracy']:>16.4f}{r['relative_silent_rate']:>16.4f}")
    print("-" * 88)
    print("读法：")
    print("  * 相对静默比例随 alpha 单调上升，说明静默可以做成连续旋钮，不必锁死在 50% 抑制预算上。")
    print("  * 若某个 alpha 的精度不低于或超过有符号通路，共享池化抑制就是一个可用的替代结构。")

    out = Path("runs/tccrp") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(f"结果已写入 {out / 'probe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
