"""抑制性神经元里有多少信息被「只看首发放」的读出丢掉了？

`trace_dynamics.py` 的观测结论是：隐藏层静默神经元的突触电导 g 长期为负
（g 最低值的中位数是 −23），也就是被负电流主动压制。在每行权重严格零和的约束下，
权重的正负号各占一半，于是「命中兴奋性输入集合」与「命中抑制性输入集合」是同等强度、
同等概率的两种证据。而当前的读出方式只统计首次发放时刻：被压制的神经元一声不吭，
它携带的那一半证据全部丢失。

这个脚本量化那一半证据值多少。对每个样本抽两组连续特征：

* `pos[b, n] = max_t g_bn(t)`：神经元的兴奋强度（含发放者与未发放者）；
* `neg[b, n] = -min_t g_bn(t)`：神经元的抑制深度，恒为非负，越大说明被压得越狠。

然后做四组对照：

* A 只用 `pos`（只保留兴奋这一半，仍比「只取首发放」多了幅度信息）；
* B 只用 `neg`（把当前读出完全丢弃的抑制证据单独拿出来，看它本身有没有判别力）；
* C `pos` 与 `neg` 拼接（把两半证据都用上）；
* E `pos - neg`（净注入幅度，不含符号分离）；
* D 当前机制的严格 TTFS 精度（由 `trainer.evaluate` 给出，作为基线）。

分类器统一用最近类中心（在训练集上做 z-score 标准化后取各类均值作为中心），
这样比较的是特征本身的信息量，不掺任何学习规则。

如果 B 明显高于随机猜测（0.10），说明抑制性神经元确实携带类别信息，静默不等于无信息；
如果 C 明显高于 D，说明把这一半接回读出是真正能提升精度的方向。

用法：
    bash tests/run_tests.sh snn_cuda/experiments/probe_bipolar.py --epochs 10
    bash tests/run_tests.sh snn_cuda/experiments/probe_bipolar.py --epochs 0   # 随机权重对照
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
    ap = argparse.ArgumentParser(description="量化被『只看首发放』丢掉的抑制性证据")
    ap.add_argument("--epochs", type=int, default=10, help="训练轮数；0 表示用随机初始权重")
    ap.add_argument("--max_train", type=int, default=8192)
    ap.add_argument("--eval_batches", type=int, default=64, help="评测用多少个 batch（每批 128）")
    ap.add_argument("--v_th_hidden", type=int, default=8)
    ap.add_argument("--tau_ticks", type=int, default=200)
    ap.add_argument("--tmbr_ticks", type=int, default=20)
    ap.add_argument("--mu_max", type=int, default=4)
    ap.add_argument("--tag", default="probe_bipolar")
    args = ap.parse_args()

    cfg = TCCRPConfig(seed=2026, mu_max=args.mu_max, tau_ticks=args.tau_ticks,
                      v_th=16, v_th_hidden=args.v_th_hidden,
                      tmbr_ticks=args.tmbr_ticks, theta_spread=4, freeze_hidden=True)
    trainer = TCCRPTrainer(cfg)
    loaders = make_image_loaders("mnist", batch_size=128, v_max=255,
                                 max_train=args.max_train, seed=1701)
    dev = trainer.device
    T = cfg.t_max
    n_h = cfg.n_hidden
    w_h = trainer.hidden.weight_t()
    th_h = trainer.theta_hidden_vec

    if args.epochs > 0:
        print(f"先训练 {args.epochs} 轮（训练样本 {args.max_train}，冻结隐藏层={cfg.freeze_hidden}）")
        for ep in range(1, args.epochs + 1):
            st = trainer.train_epoch(loaders["train"])
            print(f"  [epoch {ep:>2}/{args.epochs}] train_acc={st.get('train_acc'):.4f} "
                  f"隐藏静默={st.get('silent_hidden_rate'):.4f} "
                  f"可判内准确率={st.get('decidable_rate'):.4f}")

    def collect(loader, max_batches: int):
        pos_list, neg_list, y_list, first_list = [], [], [], []
        for bi, (counts, labels) in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            counts = counts.to(dev)
            offs, units, _ = trainer.encode(counts)
            # 电导探针：阈值关闭，膜电位收敛到 g，于是能看到负的那一半
            _t, cur, _f, _c = trainer.ext.lif_bio_forward_csr(
                offs, units, w_h, th_h, 10 ** 6, cfg.tau_ticks,
                cfg.tmbr_ticks, cfg.refract_ticks)
            # 真实前向：拿到首发放时刻（用于统计静默/抑制占比）
            _t2, _v2, first, _c2 = trainer.ext.lif_bio_forward_csr(
                offs, units, w_h, th_h, args.v_th_hidden, cfg.tau_ticks,
                cfg.tmbr_ticks, cfg.refract_ticks)
            pos_list.append(cur.amax(dim=0).float().cpu())
            neg_list.append((-cur.amin(dim=0)).float().cpu())
            first_list.append(first.cpu())
            y_list.append(labels.cpu())
            del cur
        return (torch.cat(pos_list), torch.cat(neg_list),
                torch.cat(first_list), torch.cat(y_list))

    print("\n抽取训练集特征 ...")
    P_tr, N_tr, F_tr, y_tr = collect(loaders["train"], args.eval_batches)
    print("抽取测试集特征 ...")
    P_te, N_te, F_te, y_te = collect(loaders["test"], args.eval_batches)
    n_cls = cfg.n_out
    print(f"训练特征 {tuple(P_tr.shape)}，测试特征 {tuple(P_te.shape)}")

    # 当前机制：严格 TTFS 读出
    strict = trainer.evaluate(loaders["test"], max_batches=args.eval_batches)

    results = {
        "config": {"epochs": args.epochs, "v_th_hidden": args.v_th_hidden,
                   "tmbr_ticks": args.tmbr_ticks, "tau_ticks": args.tau_ticks,
                   "mu_max": args.mu_max, "n_train": int(P_tr.shape[0]),
                   "n_test": int(P_te.shape[0])},
        "strict_ttfs": float(strict["acc"]),
        "A_pos_only": ncc_accuracy(P_tr, y_tr, P_te, y_te, n_cls),
        "B_neg_only": ncc_accuracy(N_tr, y_tr, N_te, y_te, n_cls),
        "C_pos_and_neg": ncc_accuracy(torch.cat([P_tr, N_tr], dim=1), y_tr,
                                      torch.cat([P_te, N_te], dim=1), y_te, n_cls),
        "E_pos_minus_neg": ncc_accuracy(P_tr - N_tr, y_tr, P_te - N_te, y_te, n_cls),
    }
    # 抑制证据的分布：有多少配对是被压制的
    neg_flat = N_te.flatten()
    pos_flat = P_te.flatten()
    results["fraction_g_negative"] = float((pos_flat <= 0).float().mean())
    results["neg_depth_active_vs_silent"] = {
        "silent_median": float(neg_flat[pos_flat <= 0].median()),
        "active_median": float(neg_flat[pos_flat > 0].median()),
    }
    results["strict_detail"] = {k: v for k, v in strict.items()
                                if isinstance(v, (int, float))}

    print()
    print("=" * 78)
    print(f"训练 {args.epochs} 轮 | 隐藏层阈值 {args.v_th_hidden} | "
          f"训练/测试样本 {int(P_tr.shape[0])}/{int(P_te.shape[0])}")
    print(f"g 峰值 ≤ 0 的配对比例 = {results['fraction_g_negative']:.4f}"
          f"（这些配对的神经元没有任何兴奋性证据）")
    print(f"抑制深度中位数：被压制的配对 {results['neg_depth_active_vs_silent']['silent_median']:.1f}，"
          f"兴奋的配对 {results['neg_depth_active_vs_silent']['active_median']:.1f}")
    print("-" * 78)
    print(f"{'读出方式':<34}{'测试精度':>10}")
    print(f"{'D 当前机制（严格 TTFS 首发放读出）':<34}{results['strict_ttfs']:>10.4f}")
    print(f"{'A 只用兴奋强度 max g（连续量）':<34}{results['A_pos_only']:>10.4f}")
    print(f"{'B 只用抑制深度 −min g':<34}{results['B_neg_only']:>10.4f}")
    print(f"{'E 净注入幅度 max g + min g':<34}{results['E_pos_minus_neg']:>10.4f}")
    print(f"{'C 兴奋 + 抑制拼接（512 维）':<34}{results['C_pos_and_neg']:>10.4f}")
    print("-" * 78)
    print("读法：")
    print("  * B 明显高于 0.10（随机猜测）说明抑制性神经元确实携带类别信息，静默不等于无信息。")
    print("  * C 高于 D 说明把被压制的这一半接回读出能真正提升精度，这是根治静默损失的方向。")
    print("  * A 高于 D 说明即使只保留兴奋侧，连续幅度也比「只取最早时刻」信息更多。")

    out = Path("runs/tccrp") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(f"结果已写入 {out / 'probe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
