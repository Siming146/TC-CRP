"""抑制配线预算该给多少？把「每行负权重的条数」做成可调参数直接扫。

背景（`probe_inhibition.py` 的两个实测结论）：

1. 当前 `_init_conserved` 的配对零和构造让每个神经元固定拿到 392 条正权重与 392 条负权重，
   行内兴奋总量与抑制总量严格相等（实测 256 行全部相等，幅度均值 2.504 对 2.504）。
   抑制预算被硬编码成 50%，而且整个训练过程不再改变。
2. 只保留正权重（纯兴奋通路）时判别力只有 0.2289，而完整有符号通路有 0.8114。
   判别力来自正负差分，不来自兴奋性特征提取。把抑制换成「减掉全层均值」也只有 0.3418。

于是关键问题变成：这份判别力需要多少条负权重撑着？这里把参数化写成

    n_neg = 每行的负权重条数，n_pos = n_in - n_neg，k = n_pos / n_neg

每条负权重取 -a * k，与它配对的 k 条正权重各取 +a，行和因此严格为 0，抑制总量与兴奋总量
保持相等。n_neg 变小时，抑制的**接线数**变少而每条更强（负权重幅度上界变成 k * mu_max），
这是一个干净的「少数抑制、抑制更强」参数化。n_neg 只能取 784 的因数，以保证 k 是整数：
392、196、112、98、56、28、14。

对每个 n_neg 报三件事：

* 每行正负条数与幅度，以及行和是否仍为 0（守恒不变式必须成立）；
* 用完整有符号通路的电导峰值做最近类中心分类的精度（判别力还剩多少）；
* 隐藏层静默率（抑制接线变少之后有多少神经元仍然不发放）。

权重不训练。理由是守恒转移只搬动幅度、不改变符号计数，所以符号结构的效应可以直接在
随机初始化上读出，训练后再测得到的是同一件事加噪声。

用法：
    bash tests/run_tests.sh snn_cuda/experiments/probe_neg_budget.py
    bash tests/run_tests.sh snn_cuda/experiments/probe_neg_budget.py --n_neg_list 392,196,112,98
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


def build_mu(n_out: int, n_in: int, n_neg: int, mu_max: int,
             generator: torch.Generator, device) -> torch.Tensor:
    """构造行和严格为零、且负权重条数恰为 n_neg 的整型权重。

    每条负权重取 -a*k，与它配对的 k 条正权重各取 +a（k = (n_in - n_neg) / n_neg），
    所以每行的正负总量相等、行和为 0 精确成立。
    """
    if n_in % n_neg != 0:
        raise ValueError(f"n_neg={n_neg} 不能整除 n_in={n_in}")
    k = n_in // n_neg - 1
    if k < 1:
        raise ValueError("n_neg 必须小于 n_in/2")
    perm = torch.rand((n_out, n_in), generator=generator, device=device).argsort(dim=1)
    a = torch.randint(1, mu_max + 1, (n_out, n_neg), generator=generator,
                      device=device, dtype=torch.int32)
    mu = torch.zeros((n_out, n_in), dtype=torch.int32, device=device)
    mu.scatter_(1, perm[:, :n_neg], -(a * k))
    mu.scatter_(1, perm[:, n_neg:], a.repeat_interleave(k, dim=1))
    return mu


def main() -> int:
    ap = argparse.ArgumentParser(description="扫描每行负权重的条数（抑制配线预算）")
    ap.add_argument("--n_neg_list", default="392,196,112,98,56,28,14")
    ap.add_argument("--max_train", type=int, default=8192)
    ap.add_argument("--eval_batches", type=int, default=64)
    ap.add_argument("--v_th_hidden", type=int, default=8)
    ap.add_argument("--tau_ticks", type=int, default=200)
    ap.add_argument("--tmbr_ticks", type=int, default=20)
    ap.add_argument("--mu_max", type=int, default=4)
    ap.add_argument("--tag", default="probe_neg_budget")
    args = ap.parse_args()

    cfg = TCCRPConfig(seed=2026, mu_max=args.mu_max, tau_ticks=args.tau_ticks,
                      v_th=16, v_th_hidden=args.v_th_hidden,
                      tmbr_ticks=args.tmbr_ticks, theta_spread=4, freeze_hidden=True)
    trainer = TCCRPTrainer(cfg)
    loaders = make_image_loaders("mnist", batch_size=128, v_max=255,
                                 max_train=args.max_train, seed=1701)
    dev = trainer.device
    n_h = cfg.n_hidden
    n_in = cfg.n_in
    n_cls = cfg.n_out
    th_h = trainer.theta_hidden_vec

    def features(loader, mu_t, max_batches: int):
        """返回 (电导峰值特征, 标签)。mu_t 是 (n_in, n_out) 的转置权重。"""
        feats, ys = [], []
        for bi, (counts, labels) in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            counts = counts.to(dev)
            offs, units, _ = trainer.encode(counts)
            _t, cur, _f, _c = trainer.ext.lif_bio_forward_csr(
                offs, units, mu_t, th_h, 10 ** 6, cfg.tau_ticks,
                cfg.tmbr_ticks, cfg.refract_ticks)
            feats.append(cur.amax(dim=0).float().cpu())
            ys.append(labels.cpu())
            del cur
        return torch.cat(feats), torch.cat(ys)

    def silent_rate(loader, mu_t, max_batches: int) -> float:
        fired_total, n_total = 0, 0
        for bi, (counts, _labels) in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            counts = counts.to(dev)
            offs, units, _ = trainer.encode(counts)
            _t, _v, first, _c = trainer.ext.lif_bio_forward_csr(
                offs, units, mu_t, th_h, args.v_th_hidden, cfg.tau_ticks,
                cfg.tmbr_ticks, cfg.refract_ticks)
            fired_total += int((first < cfg.t_max).sum())
            n_total += int(first.numel())
        return 1.0 - fired_total / max(1, n_total)

    rows = []
    for n_neg in [int(x) for x in args.n_neg_list.split(",") if x.strip()]:
        gen = torch.Generator(device=dev)
        gen.manual_seed(2026)
        mu = build_mu(n_h, n_in, n_neg, args.mu_max, gen, dev)
        mu_t = mu.t().contiguous()
        k = n_in // n_neg - 1

        pos_cnt = int((mu > 0).sum())
        neg_cnt = int((mu < 0).sum())
        row_pos = mu.clamp(min=0).sum(dim=1)
        row_neg = (-mu.clamp(max=0)).sum(dim=1)
        max_abs = int(mu.abs().max())

        F_tr, y_tr = features(loaders["train"], mu_t, args.eval_batches)
        F_te, y_te = features(loaders["test"], mu_t, args.eval_batches)
        acc = ncc_accuracy(F_tr, y_tr, F_te, y_te, n_cls)
        sil = silent_rate(loaders["test"], mu_t, args.eval_batches)

        rows.append({
            "n_neg": n_neg, "k": k,
            "negative_share": round(n_neg / n_in, 4),
            "positive_per_row": pos_cnt // n_h,
            "negative_per_row": neg_cnt // n_h,
            "neg_weight_magnitude": int(mu[mu < 0].abs().max()),
            "max_abs_weight": max_abs,
            "rows_with_nonzero_sum": int((row_pos != row_neg).sum()),
            "ncc_accuracy": round(acc, 4),
            "hidden_silent_rate": round(sil, 4),
        })
        print(f"[n_neg={n_neg:>3d} 抑制占比={n_neg / n_in:.4f} k={k:>2d}] "
              f"负权重幅度={rows[-1]['neg_weight_magnitude']:>3d} "
              f"精度={acc:.4f} 隐藏静默={sil:.4f} "
              f"行和不为零的行数={rows[-1]['rows_with_nonzero_sum']}")

    results = {
        "config": {"v_th_hidden": args.v_th_hidden, "tmbr_ticks": args.tmbr_ticks,
                   "tau_ticks": args.tau_ticks, "mu_max": args.mu_max,
                   "n_hidden": n_h, "n_inputs": n_in,
                   "n_train": int(F_tr.shape[0]), "n_test": int(F_te.shape[0])},
        "sweep": rows,
    }

    print()
    print("=" * 92)
    print("抑制配线预算扫描（权重不训练；行和恒为 0，抑制总量恒等于兴奋总量）")
    print(f"{'负权重条数':>10}{'抑制占比':>10}{'k':>4}{'负权重幅度':>12}"
          f"{'最近类中心精度':>16}{'隐藏静默率':>12}")
    for r in rows:
        print(f"{r['n_neg']:>10}{r['negative_share']:>10.4f}{r['k']:>4}"
              f"{r['neg_weight_magnitude']:>12}{r['ncc_accuracy']:>16.4f}"
              f"{r['hidden_silent_rate']:>12.4f}")
    print("-" * 92)
    print("读法：")
    print("  * 精度若在抑制占比降到 0.25 附近仍保持，说明判别力不需要那么多抑制配线，")
    print("    可以把抑制预算从 50% 降到生物更合理的量级而不损失表示能力。")
    print("  * 隐藏静默率随抑制占比下降而下降，说明当前 47% 的静默主要是 50% 抑制配线的产物。")
    print("  * n_neg 太小（k 很大）时负权重幅度会超出 mu_max，需要同时放宽权重上界。")

    out = Path("runs/tccrp") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(f"结果已写入 {out / 'probe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
