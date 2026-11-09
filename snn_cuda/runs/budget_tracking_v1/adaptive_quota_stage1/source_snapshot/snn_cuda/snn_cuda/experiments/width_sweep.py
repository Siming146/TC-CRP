"""转移算子的宽度极限：K = 每类几个神经元，从 1 扫到 16。

问题
----
§6.33 只测了 K ∈ {1,2,3,4,8,16} 且**全是单种子**，K=5–7、9–15 完全没测。
已知：K=1 → 0.6043、K=2 → 0.6226（峰值）、K=3 → 0.5224、… K=16 → 0.1661。
本节把曲线补齐并补种子，定出「守恒整数转移能训多宽」的确切阈值。

两种判决口径同时记录
--------------------
  * ``strict_first``：严格 TTFS——先取每类最早首事件，再在 10 类间比先后，静默/并列算错。
  * ``count_first``：类内发放计数优先、并列再用最早时刻打破（§6.33 的 0.7327 口径）。

**两者用的是同一份权重**：权重更新规则完全不变（守恒整数转移 + 纯名次竞争）。

用法：
    python -m snn_cuda.experiments.width_sweep --ks 1 2 3 4 5 6 8 12 16 --seeds 2026 1
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer


def build(seed: int, k: int, args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10, k_per_class=k,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=args.v_th, v_th_hidden=args.v_th_hidden,
        tau_ticks=args.tau_ticks, tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        theta_spread=args.theta_spread, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=args.mu_max, max_pairs=1,
        gain_delta=256, gain_max=4, use_graded_transfer=False,
        freeze_hidden=True, neuron_model="bio", seed=seed, device="cuda",
    )


@torch.no_grad()
def collect(trainer, loader, limit):
    fs, cs, ys = [], [], []
    seen = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        offsets, units, _ = trainer.encode(counts)
        fwd = trainer.forward(offsets, units)
        fs.append(fwd["first_output"].to(torch.int32).cpu())
        cs.append(fwd["count_output"].to(torch.int32).cpu())
        ys.append(labels.cpu())
        seen += counts.shape[0]
        if seen >= limit:
            break
    cut = lambda x: torch.cat(x)[:limit]  # noqa: E731
    return cut(fs), cut(cs), cut(ys)


def strict_first_acc(first, y, n_class, k, n_steps):
    b = first.shape[0]
    fo = first.view(b, n_class, k)
    per_cls = fo.min(dim=2).values
    best = per_cls.min(dim=1).values
    winners = (per_cls == best.unsqueeze(1)).sum(dim=1)
    pred = per_cls.argmin(dim=1)
    dec = (best < n_steps) & (winners == 1)
    return float(((pred == y) & dec).to(torch.float64).mean())


def count_first_acc(first, count, y, n_class, k, n_steps):
    b = first.shape[0]
    fo = first.view(b, n_class, k)
    co = count.view(b, n_class, k)
    per_cls = fo.min(dim=2).values
    sum_c = co.sum(dim=2)
    key = sum_c.to(torch.int64) * (n_steps + 1) + (n_steps - per_cls.clamp(max=n_steps))
    return float((key.argmax(dim=1) == y).to(torch.float64).mean())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="转移算子宽度极限扫描")
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8, 12, 16])
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 1])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--out", default="runs/agg_iter/width_sweep.json")
    args = p.parse_args(argv)

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)

    rows = []
    for k in args.ks:
        rec_sf, rec_cf, rec_ap = [], [], []
        for seed in args.seeds:
            cfg = build(seed, k, args)
            tr = TCCRPTrainer(cfg)
            t0 = time.time()
            ap = 0.0
            for ep in range(1, args.epochs + 1):
                st = tr.train_epoch(loaders["train"])
                ap += st["applied_per_batch_out"]
            first, count, y = collect(tr, loaders["test"], args.max_test)
            sf = strict_first_acc(first, y, cfg.n_out, k, cfg.t_max)
            cf = count_first_acc(first, count, y, cfg.n_out, k, cfg.t_max)
            rec_sf.append(sf); rec_cf.append(cf); rec_ap.append(ap / args.epochs)
            print(f"  K={k:<3} seed={seed:<6} 严格={sf:.4f}  计数优先={cf:.4f}  "
                  f"搬动/批={rec_ap[-1]:.1f}  ({time.time()-t0:.0f}s)", flush=True)
            del tr
            torch.cuda.empty_cache()
        row = {"k": k, "n_units": 10 * k,
               "strict_mean": statistics.mean(rec_sf), "strict_std": (
                   statistics.stdev(rec_sf) if len(rec_sf) > 1 else 0.0),
               "strict_per_seed": rec_sf,
               "count_mean": statistics.mean(rec_cf), "count_std": (
                   statistics.stdev(rec_cf) if len(rec_cf) > 1 else 0.0),
               "count_per_seed": rec_cf,
               "applied_per_batch": statistics.mean(rec_ap)}
        rows.append(row)
        print(f"  → K={k}: 严格 {row['strict_mean']:.4f}±{row['strict_std']:.4f}  "
              f"计数 {row['count_mean']:.4f}±{row['count_std']:.4f}", flush=True)

    print("\n" + "=" * 84)
    print(f"{'K':<5}{'输出层':<8}{'严格 TTFS':>14}{'计数优先':>14}{'搬动/批':>10}")
    for r in rows:
        print(f"{r['k']:<5}{r['n_units']:<8}{r['strict_mean']:>8.4f}±{r['strict_std']:.4f}"
              f"{r['count_mean']:>8.4f}±{r['count_std']:.4f}{r['applied_per_batch']:>10.1f}")

    here = os.path.dirname(os.path.abspath(__file__))
    out = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "rows": rows}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
