"""组合实验：把两个独立验证过有效的改动叠加。

已验证有效的两个改动
--------------------
  ① 隐藏层 256 → 1024（§6.45）：严格 TTFS 0.6265 → 0.6959（+0.069）
  ② 分级转移（§6.42，`use_graded_transfer=True`，需 max_pairs ≥ gain_max）：
     在 256 宽度、max_pairs=4 下 常量 0.5903 → 分级 Δ=256 0.6149（+0.025）

本节做 2×2 因子：{K=1, K=2} × {分级关, 分级开}，全部在隐藏层 1024 上。

注意 `max_pairs` 的语义
-----------------------
  分级关：每次固定搬 `max_pairs` 对 → 这里设 1（主线保守值）。
  分级开：`max_pairs` 变成上限，实际搬 min(batch 内最大 k, max_pairs) → 设 4 = gain_max。

两种判决口径都记录（同一份权重）：
  strict_first（严格 TTFS，静默/并列算错）、count_first（类内计数优先）。

用法：
    python -m snn_cuda.experiments.combo_sweep --seeds 2026 1 2 --epochs 10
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


def build(seed: int, k: int, graded: bool, args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=args.n_hidden, n_out=10, k_per_class=k,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=args.v_th, v_th_hidden=args.v_th_hidden,
        tau_ticks=args.tau_ticks, tmbr_ticks=args.tmbr_ticks, refract_ticks=2,
        theta_spread=args.theta_spread, hidden_theta_spread=args.hidden_theta_spread,
        mu_max=args.mu_max,
        max_pairs=args.gain_max if graded else 1,   # 分级开时 max_pairs 是上限
        gain_delta=args.gain_delta, gain_max=args.gain_max,
        use_graded_transfer=graded,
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
    p = argparse.ArgumentParser(description="组合实验：隐藏层 1024 × K × 分级转移")
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 1, 2])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2])
    p.add_argument("--graded", type=int, nargs="+", default=[0, 1], help="0=关闭 1=开启")
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--gain_delta", type=int, default=256)
    p.add_argument("--gain_max", type=int, default=4)
    p.add_argument("--out", default="runs/agg_iter/combo_sweep.json")
    args = p.parse_args(argv)

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)

    rows = []
    for k in args.ks:
        for g in args.graded:
            graded = bool(g)
            sf_l, cf_l, ap_l = [], [], []
            for seed in args.seeds:
                cfg = build(seed, k, graded, args)
                tr = TCCRPTrainer(cfg)
                t0 = time.time()
                ap = 0.0
                for ep in range(1, args.epochs + 1):
                    st = tr.train_epoch(loaders["train"])
                    ap += st["applied_per_batch_out"]
                first, count, y = collect(tr, loaders["test"], args.max_test)
                sf = strict_first_acc(first, y, cfg.n_out, k, cfg.t_max)
                cf = count_first_acc(first, count, y, cfg.n_out, k, cfg.t_max)
                sf_l.append(sf); cf_l.append(cf); ap_l.append(ap / args.epochs)
                print(f"  K={k} 分级={'开' if graded else '关'} seed={seed:<6} "
                      f"严格={sf:.4f}  计数={cf:.4f}  搬动/批={ap_l[-1]:.1f}  "
                      f"({time.time()-t0:.0f}s)", flush=True)
                del tr
                torch.cuda.empty_cache()
            row = {"k": k, "graded": graded, "n_hidden": args.n_hidden,
                   "strict_mean": statistics.mean(sf_l),
                   "strict_std": statistics.stdev(sf_l) if len(sf_l) > 1 else 0.0,
                   "count_mean": statistics.mean(cf_l),
                   "count_std": statistics.stdev(cf_l) if len(cf_l) > 1 else 0.0,
                   "applied_per_batch": statistics.mean(ap_l),
                   "strict_per_seed": sf_l, "count_per_seed": cf_l}
            rows.append(row)
            print(f"  → K={k} 分级={'开' if graded else '关'}: "
                  f"严格 {row['strict_mean']:.4f}±{row['strict_std']:.4f}  "
                  f"计数 {row['count_mean']:.4f}±{row['count_std']:.4f}", flush=True)

    print("\n" + "=" * 88)
    print(f"隐藏层 {args.n_hidden}，{args.epochs} 轮，{len(args.seeds)} 种子")
    print(f"{'配置':<22}{'严格 TTFS':>16}{'计数优先':>16}{'搬动/批':>10}")
    for r in rows:
        name = f"K={r['k']} 分级={'开' if r['graded'] else '关'}"
        print(f"{name:<22}{r['strict_mean']:>8.4f}±{r['strict_std']:.4f}"
              f"{r['count_mean']:>8.4f}±{r['count_std']:.4f}{r['applied_per_batch']:>10.1f}")
    print()
    print("参照（隐藏层 256，§6.43）：K=1 严格 0.6265   K=2 计数 0.7072")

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
