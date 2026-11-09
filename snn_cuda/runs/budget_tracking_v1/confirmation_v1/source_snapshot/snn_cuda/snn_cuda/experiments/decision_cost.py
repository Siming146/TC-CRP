"""换判决规则的**代价**：延迟、算力、位宽、静默语义——全部用可测量回答。

§6.48 说明「换判决规则（时间仲裁 → argmax 线性得分）可以在保留 S1 载体、S2 零和、
整数权重的前提下到 0.87–0.89」。本脚本量化这个替换的代价，共四项：

1. **判决延迟**：TTFS 的核心卖点是「首个输出脉冲一到即判决」。
   路线 B 必须等**整个隐藏层**的首脉冲都确定（含"静默"要等满 T）才能算得分。
   本脚本实测两个量：训练模型的输出首脉冲时刻 vs 隐藏层首脉冲的**最大值**。
2. **算力**：闭式解要攒一次 $X^\\top X$（$N\\times d^2$）并解 $d\\times d$ 方程组；
   守恒转移每 batch 只做十几次成对 ±1。两者直接计时对比。
3. **位宽**：够到 0.8898 需要多大的 $\\lvert W\\rvert$（配合 `readout_cap.py` 的扫描）。
4. **静默语义**：时间仲裁下「不发放 = 不判决（算错）」；argmax 永远给出一个答案。

用法：
    python -m snn_cuda.experiments.decision_cost --n_hidden 1024 --epochs 10
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.experiments.ceiling import collect_features
from snn_cuda.experiments.inject_readout import run_forward
from snn_cuda.experiments.inject_control import build
from snn_cuda.tccrp import TCCRPTrainer


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="换判决规则的代价：延迟 / 算力 / 位宽 / 静默")
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--mu_max", type=int, default=4)
    p.add_argument("--gain_delta", type=int, default=256)
    p.add_argument("--gain_max", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default="runs/agg_iter/decision_cost.json")
    args = p.parse_args(argv)

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = build(args.seed, args)
    trainer = TCCRPTrainer(cfg)

    print(f"训练 {args.epochs} 轮…", flush=True)
    t_train = time.time()
    for ep in range(1, args.epochs + 1):
        st = trainer.train_epoch(loaders["train"])
        print(f"  轮 {ep:>2}: 搬动/批={st['applied_per_batch_out']:.1f}  "
              f"({time.time()-t_train:.0f}s)", flush=True)
    # 单独量一次「纯学习算子」的耗时：用同一份 fwd 反复调用 learn
    t_learn = 0.0
    n_learn = 0
    for counts, labels in loaders["train"]:
        counts = counts.to(trainer.device)
        labels = labels.to(trainer.device)
        offs, units, _ = trainer.encode(counts)
        fwd = trainer.forward(offs, units)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        trainer.learn(fwd["first_hidden"], labels, fwd, max_pairs=cfg.max_pairs)
        torch.cuda.synchronize()
        t_learn += time.perf_counter() - t0
        n_learn += 1
        if n_learn >= 50:
            break
    learn_ms = t_learn / n_learn * 1e3

    # ---- 1. 判决延迟 ----
    f1, _c1, _y1 = run_forward(trainer, loaders["test"], args.max_test)
    fo = f1.view(-1, 10)                      # 输出层 10 个神经元的首脉冲时刻
    T = cfg.t_max
    out_first = fo.min(dim=1).values          # 「第一个输出脉冲」= 判决时刻
    fired = (out_first < T)
    f_hid, _v, _g, _y = collect_features(trainer, loaders["test"], args.max_test)
    hid_first = f_hid.float()
    hid_max = hid_first.max(dim=1).values     # 路线 B 必须等到这个时刻
    hid_silent = (hid_first >= T).any(dim=1)  # 是否存在永不发放的隐藏神经元

    def stats(x):
        x = x.float()
        return {"mean": float(x.mean()), "median": float(x.median()),
                "p90": float(x.quantile(0.9)), "max": float(x.max())}

    lat = {
        "t_max": T,
        "output_first_spike": {**stats(out_first), "fired_rate": float(fired.float().mean())},
        "hidden_max_first_spike": stats(hid_max),
        "has_silent_hidden": float(hid_silent.float().mean()),
    }
    print("\n[1] 判决延迟")
    print(f"  训练模型「首个输出脉冲」时刻：均值 {lat['output_first_spike']['mean']:.0f}"
          f"  中位 {lat['output_first_spike']['median']:.0f}"
          f"  p90 {lat['output_first_spike']['p90']:.0f}"
          f"  有发放比例 {lat['output_first_spike']['fired_rate']:.3f}")
    print(f"  隐藏层首脉冲的**最大值**（路线 B 必须等到它）："
          f"均值 {lat['hidden_max_first_spike']['mean']:.0f}"
          f"  中位 {lat['hidden_max_first_spike']['median']:.0f}"
          f"  最大 {lat['hidden_max_first_spike']['max']:.0f}")
    print(f"  存在「永不发放」隐藏神经元的样本比例：{lat['has_silent_hidden']:.3f}")

    # ---- 1b. 弃权率：时间仲裁下「不发放」的样本占比 ----
    fo_i = f1.view(-1, 10).to(torch.int64)
    per_cls = fo_i
    best = per_cls.min(dim=1).values
    winners = (per_cls == best.unsqueeze(1)).sum(dim=1)
    decisive = (best < T) & (winners == 1)          # 严格 TTFS 的「可判决」掩码
    yv = _y1.view(-1)
    cov = float(decisive.float().mean())
    acc_cov = float(((per_cls.argmin(1) == yv) & decisive).sum().item()) / max(int(decisive.sum()), 1)
    acc_all = float(((per_cls.argmin(1) == yv) & decisive).float().mean())
    abst = {"coverage": cov, "accuracy_given_decisive": acc_cov,
            "strict_accuracy": acc_all, "abstain_rate": 1.0 - cov}
    print(f"\n[1b] 弃权率")
    print(f"  可判决（有唯一最早输出脉冲）的样本比例 = {cov:.3f}"
          f" → **弃权 {abst['abstain_rate']:.3f}**")
    print(f"  在可判决样本上的条件精度 = {acc_cov:.4f}"
          f"；严格 TTFS（弃权算错）= {acc_all:.4f}")

    # ---- 2. 算力 ----
    f_tr_feat, _vt, _gt, _yt = collect_features(trainer, loaders["train"], args.max_train - 1000)
    X = f_tr_feat.float().to("cuda")
    d = X.shape[1]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    G = X.t() @ X
    Y = torch.nn.functional.one_hot(
        torch.randint(0, 10, (X.shape[0],), device="cuda"), 10).float()
    B_ = X.t() @ Y
    torch.linalg.solve(G + 1e-1 * torch.eye(d, device="cuda"), B_)
    torch.cuda.synchronize()
    solve_s = time.perf_counter() - t0
    macs = X.shape[0] * d * d
    comp = {"solve_seconds": solve_s, "gram_macs": macs, "d": d, "n": int(X.shape[0]),
            "learn_ms_per_batch": learn_ms,
            "batches_per_epoch": (args.max_train + args.batch - 1) // args.batch}
    comp["transfer_seconds_per_epoch"] = (learn_ms / 1e3) * comp["batches_per_epoch"]
    comp["solve_over_transfer_epoch"] = solve_s / max(comp["transfer_seconds_per_epoch"], 1e-9)
    print("\n[2] 算力")
    print(f"  闭式解一次（攒 Gram + 解方程，N={comp['n']}, d={d}）：{solve_s*1e3:.0f} ms"
          f"  ≈ {macs/1e9:.1f} G-MAC")
    print(f"  守恒转移纯学习算子：{learn_ms:.3f} ms/batch"
          f"  → 每轮 {comp['transfer_seconds_per_epoch']*1e3:.1f} ms"
          f"（{comp['batches_per_epoch']} batch）")
    comp["forward_seconds_per_epoch"] = (time.time() - t_train) / args.epochs - comp["transfer_seconds_per_epoch"]
    print(f"  闭式解 / 转移一轮 = {comp['solve_over_transfer_epoch']:.2f}×"
          f"（<1 表示闭式解比一轮转移还便宜）")
    print(f"  对照：含前向的完整一轮训练 ≈ "
          f"{(time.time()-t_train)/args.epochs:.1f} s，其中转移算子仅 "
          f"{comp['transfer_seconds_per_epoch']:.2f} s")

    # ---- 4. 静默语义 ----
    sem = {"strict_silence_is_wrong": True,
           "argmax_always_answers": True,
           "output_fired_rate": float(fired.float().mean())}
    print("\n[4] 静默语义")
    print(f"  时间仲裁：未发放即算错（严格 TTFS）；实测输出层有发放的样本比例 "
          f"{sem['output_fired_rate']:.3f}")
    print("  argmax 线性得分：任何输入都会给出一个类别，不存在「不判决」状态")

    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "latency": lat, "compute": comp,
                   "semantics": sem, "abstention": abst,
                   "train_seconds": time.time() - t_train},
                  fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
