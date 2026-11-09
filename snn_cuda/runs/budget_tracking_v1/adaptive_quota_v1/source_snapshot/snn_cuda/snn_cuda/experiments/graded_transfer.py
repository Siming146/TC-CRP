"""分级转移（graded transfer）的端到端对比：补上 tc_crp.md §5.3 声明但实现漏接的那一环。

背景
----
`tc_crp.md` §5.3 声明：$$k=\\mathrm{clamp}(\\lceil \\text{gap}/\\Delta\\rceil,1,k_{\\max})$$，
「gap 越大说明输得越惨，这一次搬动的预算就越多」。但实现里 $k$ 只进入**投票内核**
（缩放票数幅度，影响的是排序），**转移内核用的是常量 `max_pairs`**——"输得越惨搬得越多"
从未生效。

本脚本把小节改动（`TCCRPConfig.use_graded_transfer`）打开后做端到端对比：

  * **常量**（旧行为，`use_graded_transfer=False`）：每次固定搬 `max_pairs` 对。
  * **分级**（新行为，`use_graded_transfer=True`）：搬动对数 = min(batch 内该神经元的最大 k, max_pairs)。

先验诊断（见 §6.42 的前置测量）：$\\Delta=16$ 时 $k$ 在 81% 的样本上已经饱和到上限，
分级退化；$\\Delta=256$ 时 $k$ 才真正有分布。因此本脚本同时扫 $\\Delta\\in\\{16,256\\}$。

用法：
    python -m snn_cuda.experiments.graded_transfer --seeds 2026 1 2 3 4 --epochs 15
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


def build(seed: int, graded: bool, max_pairs: int, gain_delta: int, gain_max: int,
          v_th: int) -> TCCRPConfig:
    return TCCRPConfig(
        n_in=784, n_hidden=256, n_out=10, k_per_class=1,
        t_max=1024, encode_mode="quantized_latency", n_levels=256, bright_first=True,
        v_th=v_th, v_th_hidden=8, tau_ticks=200, tmbr_ticks=20, refract_ticks=2,
        theta_spread=4, hidden_theta_spread=8, mu_max=4,
        max_pairs=max_pairs, gain_delta=gain_delta, gain_max=gain_max,
        use_graded_transfer=graded, freeze_hidden=True,
        neuron_model="bio", seed=seed, device="cuda",
    )


@torch.no_grad()
def test_acc(trainer, loader, limit):
    correct = total = 0
    for counts, labels in loader:
        counts = counts.to(trainer.device, non_blocking=True)
        labels = labels.to(trainer.device)
        offsets, units, _ = trainer.encode(counts)
        fwd = trainer.forward(offsets, units)
        pred, dec, _nw, _mt = trainer.strict_ttfs_predict(fwd["first_output"], trainer.cfg.t_max)
        correct += int(((pred == labels) & dec).sum().item())
        total += labels.numel()
        if total >= limit:
            break
    return correct / max(1, total)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="分级转移端到端对比")
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--max_pairs", type=int, default=4,
                   help="常量模式下每次搬动的对数 = 上限；分级模式下为上限")
    p.add_argument("--gain_max", type=int, default=4)
    p.add_argument("--gain_deltas", type=int, nargs="+", default=[16, 256])
    p.add_argument("--out", default="runs/agg_iter/graded_transfer.json")
    args = p.parse_args(argv)

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)

    # (标签, graded, gain_delta)
    configs = [("常量 max_pairs=%d（旧行为）" % args.max_pairs, False, args.gain_deltas[0])]
    for d in args.gain_deltas:
        configs.append((f"分级 Δ={d}", True, d))

    results = []
    for name, graded, delta in configs:
        per_seed, applied = [], []
        for seed in args.seeds:
            cfg = build(seed, graded, args.max_pairs, delta, args.gain_max, args.v_th)
            tr = TCCRPTrainer(cfg)
            t0 = time.time()
            ap = 0.0
            for ep in range(1, args.epochs + 1):
                st = tr.train_epoch(loaders["train"])
                ap += st["applied_per_batch_out"]
            acc = test_acc(tr, loaders["test"], args.max_test)
            per_seed.append(acc)
            applied.append(ap / args.epochs)
            print(f"  {name:<28} seed={seed:<6} acc={acc:.4f}  "
                  f"applied/batch={applied[-1]:.2f}  ({time.time()-t0:.0f}s)", flush=True)
            del tr
            torch.cuda.empty_cache()
        results.append({"name": name, "graded": graded, "gain_delta": delta,
                        "per_seed": per_seed, "mean": statistics.mean(per_seed),
                        "std": statistics.stdev(per_seed) if len(per_seed) > 1 else 0.0,
                        "applied_per_batch_mean": statistics.mean(applied)})
        print(f"  → {name}: {results[-1]['mean']:.4f} ± {results[-1]['std']:.4f}  "
              f"(applied/batch {results[-1]['applied_per_batch_mean']:.2f})", flush=True)

    print("\n" + "=" * 78)
    print(f"{'配置':<30}{'测试精度':>12}{'标准差':>10}{'搬动/批':>10}")
    for r in results:
        print(f"{r['name']:<30}{r['mean']:>12.4f}{r['std']:>10.4f}"
              f"{r['applied_per_batch_mean']:>10.2f}")

    here = os.path.dirname(os.path.abspath(__file__))
    out = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "results": results}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
