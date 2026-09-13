"""§6.47 复核：在**同一次进程调用**内重测隐藏层宽度 / 分级转移 / K 三个因子。

为什么要重测
------------
`DataLoader(shuffle=True)` 消耗的是**全局** torch RNG，而各实验脚本（`run_tccrp.py`
除外）都没有设置它，于是**每次进程调用**的样本顺序都不同。后果：

  * 同一脚本内的多种子比较**有效**（整个调用只建一次 loader，共享同一数据顺序）；
  * **跨脚本调用**的同配置比较带一个未知偏移——实测 `combo_sweep.py` 的
    K=1/分级关 = 0.6817 与 `width_sweep.py` 的同配置 = 0.6959 差 0.0141，
    而同一调用内的种子间标准差只有 0.0020。

因此 §6.42 / §6.43 / §6.45 / §6.46 中所有**跨调用**的数字都需要在同一次调用内重测。
`make_image_loaders` 现在会 `torch.manual_seed(seed)`，本脚本先把三个因子放进
**一个进程**跑，配置去重后共享同一份数据顺序，再拆成三张表输出。

设计
----
候选配置集合 = 各 arm 声明的 (n_hidden, K, graded) 三元组的**并集**（去重），
每个配置 × 每个种子只训练一次；三张表都从这同一份结果里取数。这样
「256 → 512 → 1024」「分级开 vs 关」「K=1 vs K=2」三组对比的每个数字都严格同源，
不再有任何跨调用偏移。

用法：
    python -m snn_cuda.experiments.reverify --arms width graded k
    python -m snn_cuda.experiments.reverify --arms width --hidden 256 512 1024
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.tccrp import TCCRPConfig, TCCRPTrainer
from snn_cuda.experiments.width_sweep import collect, count_first_acc, strict_first_acc

# 各 arm 声明的配置三元组（n_hidden, K, graded）
ARM_SPECS = {
    "width": "隐藏层宽度（K=1、分级开）",
    "graded": "分级转移（隐藏层 1024、K=1）",
    "k": "转移宽度 K（隐藏层 1024、分级开）",
}


def arm_configs(arm: str, args) -> list[tuple[int, int, bool]]:
    if arm == "width":
        return [(h, 1, True) for h in args.widths]
    if arm == "graded":
        # --graded_ks 默认为 [1]；传 2 可补齐 §6.46 的 2×2（K=2 × 分级开/关）
        return [(args.hidden, k, g) for k in args.graded_ks for g in (False, True)]
    if arm == "k":
        return [(args.hidden, k, True) for k in args.ks]
    raise ValueError(f"未知 arm: {arm}（可选 {sorted(ARM_SPECS)}）")


def build(seed: int, n_hidden: int, k: int, graded: bool, args) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=n_hidden, n_out=10, k_per_class=k,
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


def train_one(loaders, seed: int, n_hidden: int, k: int, graded: bool, args) -> dict:
    cfg = build(seed, n_hidden, k, graded, args)
    tr = TCCRPTrainer(cfg)
    t0 = time.time()
    ap = 0.0
    for _ in range(args.epochs):
        st = tr.train_epoch(loaders["train"])
        ap += st["applied_per_batch_out"]
    first, count, y = collect(tr, loaders["test"], args.max_test)
    rec = {
        "n_hidden": n_hidden, "k": k, "graded": graded, "seed": seed,
        "strict": strict_first_acc(first, y, cfg.n_out, k, cfg.t_max),
        "count": count_first_acc(first, count, y, cfg.n_out, k, cfg.t_max),
        "applied_per_batch": ap / args.epochs,
        "seconds": time.time() - t0,
    }
    del tr
    torch.cuda.empty_cache()
    return rec


def agg(vals: list[float]) -> tuple[float, float]:
    return (statistics.mean(vals),
            statistics.stdev(vals) if len(vals) > 1 else 0.0)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="§6.47 跨调用复核：单进程内重测三个因子")
    p.add_argument("--arms", nargs="+", default=["width", "graded", "k"],
                   choices=sorted(ARM_SPECS))
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 1, 2])
    p.add_argument("--widths", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2])
    p.add_argument("--graded_ks", type=int, nargs="+", default=[1],
                   help="graded arm 用哪些 K（传 2 补齐 2×2）")
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--theta_spread", type=int, default=4)
    p.add_argument("--hidden_theta_spread", type=int, default=8)
    p.add_argument("--tau_ticks", type=int, default=200)
    p.add_argument("--tmbr_ticks", type=int, default=20)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--gain_delta", type=int, default=256)
    p.add_argument("--gain_max", type=int, default=4)
    p.add_argument("--out", default="runs/agg_iter/reverify.json")
    args = p.parse_args(argv)

    combos = sorted({c for arm in args.arms for c in arm_configs(arm, args)})
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)

    print(f"arms: {', '.join(args.arms)}  ({len(combos)} 个去重配置 × "
          f"{len(args.seeds)} 种子 = {len(combos) * len(args.seeds)} 次训练)")
    print(f"数据顺序：单次调用内共享（seed=1701），全部配置严格同源\n", flush=True)

    results: list[dict] = []
    for (h, k, graded), seed in itertools.product(combos, args.seeds):
        rec = train_one(loaders, seed, h, k, graded, args)
        results.append(rec)
        print(f"  隐藏={h:<5} K={k} 分级={'开' if graded else '关'} "
              f"seed={seed:<6} 严格={rec['strict']:.4f}  计数={rec['count']:.4f}  "
              f"搬动/批={rec['applied_per_batch']:.1f}  ({rec['seconds']:.0f}s)",
              flush=True)

    def lookup(h, k, graded):
        return [r for r in results
                if r["n_hidden"] == h and r["k"] == k and r["graded"] == graded]

    tables: dict[str, list[dict]] = {}

    if "width" in args.arms:
        rows = []
        for h in args.widths:
            rs = lookup(h, 1, True)
            s, ss = agg([r["strict"] for r in rs])
            c, cs = agg([r["count"] for r in rs])
            rows.append({"n_hidden": h, "strict_mean": s, "strict_std": ss,
                         "count_mean": c, "count_std": cs,
                         "strict_per_seed": [r["strict"] for r in rs]})
        tables["width"] = rows
        print("\n" + "=" * 78)
        print("表 1｜隐藏层宽度（K=1、分级开）")
        print(f"  {'隐藏层':<8}{'严格 TTFS':>16}{'计数优先':>16}")
        for r in rows:
            print(f"  {r['n_hidden']:<8}{r['strict_mean']:>10.4f}±{r['strict_std']:.4f}"
                  f"{r['count_mean']:>10.4f}±{r['count_std']:.4f}")
        if len(rows) > 1:
            d = rows[-1]["strict_mean"] - rows[0]["strict_mean"]
            print(f"  → {rows[0]['n_hidden']} → {rows[-1]['n_hidden']} 净增 {d:+.4f}")

    if "graded" in args.arms:
        rows = []
        for k in args.graded_ks:
            for g in (False, True):
                rs = lookup(args.hidden, k, g)
                s, ss = agg([r["strict"] for r in rs])
                c, cs = agg([r["count"] for r in rs])
                ap = statistics.mean([r["applied_per_batch"] for r in rs])
                rows.append({"k": k, "graded": g, "strict_mean": s,
                             "strict_std": ss, "count_mean": c, "count_std": cs,
                             "applied_per_batch": ap,
                             "strict_per_seed": [r["strict"] for r in rs]})
        tables["graded"] = rows
        print("\n" + "=" * 78)
        print(f"表 2｜分级转移（隐藏层 {args.hidden}）")
        for r in rows:
            print(f"  分级={'开' if r['graded'] else '关'}: "
                  f"严格 {r['strict_mean']:.4f}±{r['strict_std']:.4f}  "
                  f"计数 {r['count_mean']:.4f}±{r['count_std']:.4f}  "
                  f"搬动/批 {r['applied_per_batch']:.1f}")
        for k in args.graded_ks:
            pair = [r for r in rows if r["k"] == k]
            if len(pair) == 2:
                print(f"  → K={k} 分级带来的差 "
                      f"{pair[1]['strict_mean'] - pair[0]['strict_mean']:+.4f}")

    if "k" in args.arms:
        rows = []
        for k in args.ks:
            rs = lookup(args.hidden, k, True)
            s, ss = agg([r["strict"] for r in rs])
            c, cs = agg([r["count"] for r in rs])
            rows.append({"k": k, "strict_mean": s, "strict_std": ss,
                         "count_mean": c, "count_std": cs,
                         "strict_per_seed": [r["strict"] for r in rs]})
        tables["k"] = rows
        print("\n" + "=" * 78)
        print(f"表 3｜转移宽度 K（隐藏层 {args.hidden}、分级开）")
        for r in rows:
            print(f"  K={r['k']}: 严格 {r['strict_mean']:.4f}±{r['strict_std']:.4f}  "
                  f"计数 {r['count_mean']:.4f}±{r['count_std']:.4f}")

    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "combos": combos, "runs": results,
                   "tables": tables}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
