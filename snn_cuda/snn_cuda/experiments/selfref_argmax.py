"""用户方案：**输出层 LIF 继续运行以产生 t̂（只用于生成投票），判决改由 argmax 做**。

目标：把 §6.52 丢掉的两样东西同时保住——`≺` 比较与**自指**（t̂ 是神经元自己的放电时刻）——
同时拿到 argmax 判决的精度。

一个必须先解决的对齐问题（本节新发现）
--------------------------------------
原版 ≺ 投票对「t̂ **之前**活跃的线」+1、对「t̂ **之后**活跃的线」−1。
于是它对线性得分的影响是：

$$\\Delta\\Big(\\textstyle\\sum_j W_{ij}f_j\\Big)=\\sum_{j\\in C}f_j-\\sum_{j\\in\\bar C}f_j
\\;<\\;0\\quad(\\text{因为 }\\bar C\\text{ 的时刻更大})$$

**即原版投票在"late 口径"的 argmax 下是反向的**（这解释了 §6.37.2「训练所得权重当线性读出只有 0.0034」）。
而在 $-f$（**early 口径**，$s_i=-\\sum_j W_{ij}f_j$）下 $\\Delta s_i>0$，**方向一致**。
所以判决必须取 early 口径的 argmax。

三档对照（其余全部相同：同一冻结隐藏层、同一守恒 ±1 配对转移算子、同 $|W|\\le B$、同 $k$）
--------------------------------------------------------------------------------------
| 档 | 判决 | 立场 s 的来源 |
|---|---|---|
| `first` | 最早越阈（原版基线） | 时间竞争（原版） |
| `argmax_early` | $-\\sum_j W_{ij}f_j$ 的 argmax | 时间竞争（**照原版训练，只换判决**） |
| `argmax_stance` | 同上 | argmax 违例（**立场也换成 argmax，但 ≺ 的参考仍是 LIF 的 t̂**） |

三档的**投票都仍是 `≺` + 自指**：比较每条线与**该神经元自己的放电时刻 t̂**（取自真实 LIF）。
这正是「LIF 只用来产生 t̂」的字面实现。

用法：
    python -m snn_cuda.experiments.selfref_argmax --bound 48 --pairs 128 --epochs 100
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.experiments.arbiter_compare import prepare, temporal_first
from snn_cuda.experiments.ceiling import build_cfg
from snn_cuda.tccrp import TCCRPTrainer


def score(W, f, sign, dev):
    """整数得分：sign=+1 → Σ W f（late 口径）；sign=-1 → −Σ W f（early 口径）。"""
    s = f.to(device=dev, dtype=torch.float64) @ W.t().to(torch.float64)
    return (sign * s).cpu()


def judge_scores(S, y):
    """argmax 判决：唯一最高才算可判决。返回 (accuracy, pred, uniq)。"""
    best = S.max(dim=1).values
    uniq = (S == best.unsqueeze(1)).sum(dim=1) == 1
    pred = S.argmax(1)
    return float(((pred == y) & uniq).float().mean()), pred, uniq


def stance_and_gap(mode, that, y, S, T, gain_delta):
    """返回 (stance (B,N) int32, gap (B,N) int32)。stance=+1 推早、-1 推晚、0 无票。

    ``temporal`` 分支**逐条对应**原版 `tccrp_vote_kernel` 的输出层立场规则：
      * 本神经元属正确类：静默 → s=+1（静默保护，gap=gain_delta）；
        被错误类抢了先 → s=+1，gap = t_correct − t_wrong_min；否则 s=0
      * 本神经元属错误类：比正确类早 → s=−1，gap = t_correct − t_hat；否则 s=0
    ``argmax`` 分支把判据换成"正确类的整数得分没有严格最大"，
    但 **≺ 的参考仍是 LIF 给出的 t_hat**（自指保留）。
    """
    B, N = that.shape
    dev = that.device
    zero = torch.zeros(B, N, dtype=torch.int32, device=dev)
    is_correct = torch.zeros(B, N, dtype=torch.bool, device=dev)
    is_correct.scatter_(1, y.view(-1, 1), True)

    if mode == "temporal":
        t_correct = that.gather(1, y.view(-1, 1)).squeeze(1)                 # (B,)
        that_m = that.clone()
        that_m.scatter_(1, y.view(-1, 1), T)
        t_wrong_min = that_m.min(dim=1).values                               # (B,)
        silent = t_correct >= T
        beat = (~silent) & (t_wrong_min < t_correct)
        need = silent | beat                                                 # (B,)
        g = torch.where(silent, torch.full_like(t_correct, gain_delta),
                        (t_correct - t_wrong_min).clamp(min=0))
        push_late = (~is_correct) & (that < t_correct.unsqueeze(1))
        s = torch.where((need.unsqueeze(1) & is_correct),
                        torch.ones_like(zero), zero)
        s = torch.where(push_late, -torch.ones_like(zero), s)
        gap = torch.where(need.unsqueeze(1) & is_correct,
                          g.unsqueeze(1).expand(B, N), zero)
        gap = torch.where(push_late,
                          (t_correct.unsqueeze(1) - that).clamp(min=0), gap)
    else:
        Sy = S.gather(1, y.view(-1, 1)).squeeze(1)
        Sm = S.clone()
        Sm.scatter_(1, y.view(-1, 1), float("-inf"))
        Sbest = Sm.max(dim=1).values
        comp = Sm.argmax(1)
        need = Sy <= Sbest                                                   # (B,)
        is_comp = torch.zeros(B, N, dtype=torch.bool, device=dev)
        is_comp.scatter_(1, comp.view(-1, 1), True)
        # 得分差没有时间量纲，映射到与时间口径同量级的 gap（除以 gain_delta 前先归一到 T）
        d = (Sbest - Sy).clamp(min=0)
        dmax = d.max().clamp(min=1.0)
        g = (d / dmax * gain_delta).clamp(min=1).to(torch.int32)
        both = need.unsqueeze(1) & (is_correct | is_comp)
        s = torch.where(need.unsqueeze(1) & is_correct, torch.ones_like(zero), zero)
        s = torch.where(need.unsqueeze(1) & is_comp, -torch.ones_like(zero), s)
        gap = torch.where(both, g.unsqueeze(1).expand(B, N), zero)
    return s, gap


def run(args, trainer, tr, va, te):
    tr_off, tr_un, tr_f, tr_y = tr
    n_out, d = 10, tr_f.shape[1]
    W = torch.zeros(n_out, d, dtype=torch.int32, device=trainer.device)
    B, k, T = args.bound, args.pairs, trainer.cfg.t_max
    sign = -1 if args.decide == "argmax_early" else 1
    n = tr_f.shape[0]
    hist = []

    def evaluate(off, un, f, y):
        """**同一份权重、两种判决同时报告**——这是本实验的关键对照。"""
        that = temporal_first(trainer, off, un, W)          # 真实 LIF 的 t̂
        best = that.min(dim=1).values
        uniq_t = (that == best.unsqueeze(1)).sum(dim=1) == 1
        ok = (best < T) & uniq_t
        first_acc = float(((that.argmin(1) == y) & ok).float().mean())
        S = score(W, f, sign, trainer.device)
        am_acc, pred, uniq = judge_scores(S, y)
        if args.decide == "first":
            return first_acc, that, S, uniq, first_acc, am_acc
        return am_acc, that, S, uniq, first_acc, am_acc

    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(n)
        applied = blocked = viol = 0
        t0 = time.time()
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            fb, yb = tr_f[idx], tr_y[idx]
            that = temporal_first(trainer, tr_off[idx], tr_un[idx], W)
            S = score(W, fb, sign, trainer.device)
            st_mode = "temporal" if args.decide == "argmax_early" else "argmax"
            s, gap = stance_and_gap(st_mode, that, yb, S, T, args.gain_delta)
            kk = ((gap + args.gain_delta - 1) // args.gain_delta).clamp(1, args.gain_max)
            Wgt = (s * kk).to(torch.int64)                  # (B, 10)
            active = (s != 0) & (kk > 0)
            if not bool(active.any()):
                continue
            viol += int(active.sum())
            # ---- ≺ 比较（自指）：每条线与该神经元自己的放电时刻 t̂ 比 ----
            C = (fb[:, None, :] < that[:, :, None]).to(torch.int64)          # 因果侧
            Cb = ((fb[:, None, :] > that[:, :, None]) &
                  (fb[:, None, :] < T)).to(torch.int64)                      # 反因果侧
            Wg = torch.where(active, Wgt, torch.zeros_like(Wgt))
            V = torch.einsum("bi,bid->id", Wg, C) - torch.einsum("bi,bid->id", Wg, Cb)
            for c in range(n_out):
                v = V[c]
                if not bool(v.any()):
                    continue
                order = torch.argsort(v, descending=True)
                plus, minus = order[:k], order[-k:]
                Wc = W[c].cpu()
                ok = (Wc[plus] < B) & (Wc[minus] > -B)
                n_ok = int(ok.sum())
                blocked += k - n_ok
                if n_ok:
                    p_ok, m_ok = plus[ok], minus[ok]
                    Wc.scatter_add_(0, p_ok, torch.ones(n_ok, dtype=torch.int32))
                    Wc.scatter_add_(0, m_ok, -torch.ones(n_ok, dtype=torch.int32))
                    W[c].copy_(Wc.to(trainer.device))
                    applied += n_ok
        va_out = evaluate(va[0], va[1], va[2], va[3])
        te_out = evaluate(te[0], te[1], te[2], te[3])
        va_acc, te_acc = va_out[0], te_out[0]
        hist.append({"epoch": ep, "val": va_acc, "test": te_acc,
                     "val_first": va_out[4], "test_first": te_out[4],
                     "val_argmax": va_out[5], "test_argmax": te_out[5],
                     "applied": applied, "blocked": blocked, "violations": viol,
                     "rowsum_max": int(W.sum(1).abs().max()),
                     "seconds": round(time.time() - t0, 2)})
        print(f"  [{args.decide}] 轮 {ep:>3}: "
              f"test 首脉冲={te_out[4]:.4f}  argmax={te_out[5]:.4f}  "
              f"(训练用它={te_acc:.4f})  搬动={applied:<7} 违例={viol:<6} "
              f"行和={int(W.sum(1).abs().max())}  ({time.time()-t0:.1f}s)", flush=True)
    return W, hist


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="LIF 只产 t̂，判决用 argmax（保住 ≺ 与自指）")
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--bound", type=int, default=48)
    p.add_argument("--pairs", type=int, default=128)
    p.add_argument("--gain_delta", type=int, default=256)
    p.add_argument("--gain_max", type=int, default=4)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--max_train", type=int, default=30000)
    p.add_argument("--max_val", type=int, default=3000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--dataset", default="mnist")
    p.add_argument("--decide", choices=["argmax_early", "argmax_late", "argmax_stance"],
                   default="argmax_early")
    p.add_argument("--out", default="runs/agg_iter/selfref_argmax.json")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    loaders = make_image_loaders(args.dataset, batch_size=args.batch, v_max=255,
                                 max_train=60000, seed=1701)
    tr = TCCRPTrainer(build_cfg(args, args.n_hidden))
    t0 = time.time()
    all_tr = prepare(tr, loaders["train"], args.max_train + args.max_val, args.batch)
    tr_set = tuple(x[:args.max_train] for x in all_tr)
    va_set = tuple(x[args.max_train:args.max_train + args.max_val] for x in all_tr)
    te_set = prepare(tr, loaders["test"], args.max_test, args.batch)
    print(f"训练 {tuple(tr_set[2].shape)} 验证 {tuple(va_set[2].shape)} "
          f"测试 {tuple(te_set[2].shape)}  ({time.time()-t0:.0f}s)", flush=True)

    W, hist = run(args, tr, tr_set, va_set, te_set)
    best = max(hist, key=lambda h: h["val"])
    print(f"\n  [{args.decide}] 最好一轮：轮 {best['epoch']}  val={best['val']:.4f}  "
          f"test={best['test']:.4f}")
    print(f"  末轮：val={hist[-1]['val']:.4f}  test={hist[-1]['test']:.4f}  "
          f"行和={hist[-1]['rowsum_max']}")

    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "history": hist,
                   "best": best, "final": hist[-1]}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
