"""架构上限 vs 学习规则上限：10 × n_hidden 的**零和整数**读出头，最好能到多少？

要回答的问题
------------
`ceiling.py` 测出的 f = 0.8898 是「1024 维隐藏层首脉冲时刻 → 10 类」的
**自由 float 闭式岭回归**（带截距、5 折 CV）。而 TC-CRP 的输出层形状是
**10 × 1024（10240 个权重）**——与那条读出行**权重个数完全相同**。
两者的差别只有一件：**权重是怎么定出来的**（闭式最小二乘 vs 守恒整数转移）。

所以 0.6903 → 0.8898 这 0.20 的缺口，必须先拆成两半：

  * **架构上限**：固定"10 个输出神经元、每行 1024 个带符号整数、行和为零"这个约束，
    只把权重换成**最优**的，能到多少？（本脚本测这个）
  * **学习规则上限**：守恒整数转移实际拿到 0.6903（§6.47.6），离架构上限差多少？

如果架构上限远高于 0.6903，则瓶颈纯粹在**学习规则**，且这个数就是改进算子的明确靶子；
如果架构上限本身就 ≈0.69，则 0.8898 在这个架构下**不可达**，缺口是结构性的。

关键推导：零和约束在中心化特征下是自动满足的
--------------------------------------------
设 $X_c = X(I - \frac{1}{n}\mathbf{1}\mathbf{1}^\top)$ 为**按列中心化**的特征。
对任意 $w$，把 $w$ 拆成 $w = w_\perp + \bar w\mathbf{1}$：
$X_c w = X_c w_\perp$（因为 $X_c\mathbf{1}=0$），故残差只依赖 $w_\perp$，
而岭惩罚 $\|w\|^2 = \|w_\perp\|^2 + \|w_\parallel\|^2$ 在 $\bar w = 0$ 时最小。

**因此「中心化特征 + 无截距 + 岭回归」的最优解自动行和为零**——
零和约束（S2）不需要外挂拉格朗日乘子，是结构性满足的。

量化
----
对闭式解做**全局定标**后取整（保相对幅度），再把取整带来的均值残差减掉以恢复零和，
然后扫描幅值上界 $B$。$B=\infty$ 一行即「S1+S2 下的架构上限」。

用法：
    python -m snn_cuda.experiments.readout_cap --n_hidden 1024
    python -m snn_cuda.experiments.readout_cap --n_hidden 256 1024 --bounds 4 8 16 32 64
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.experiments.ceiling import collect_features


def fit_zero_sum(Xtr, Ytr, lam: float):
    """中心化 + 无截距 + 岭回归 → 行和自动为零的读出头。返回 W (n_feat, n_out)。"""
    mu = Xtr.mean(0, keepdim=True)
    Xc = Xtr - mu
    d = Xc.shape[1]
    A = Xc.t() @ Xc + lam * torch.eye(d, device=Xc.device)
    return torch.linalg.solve(A, Xc.t() @ Ytr), mu


def quantize(W: torch.Tensor, bound: int) -> torch.Tensor:
    """全局定标到 max|W| = bound 后取整，再减掉均值（**近似**恢复列和为零）。

    注意：末尾的 ``round`` 会重新引入非零列和（实测残差可达 ±2）。
    在"整数守恒"语境下这不可接受，请改用 :func:`quantize_exact`。
    本函数保留是为了让 §6.48 已记录的数字仍可复现。
    """
    m = W.abs().max()
    if m <= 0:
        return W
    Wq = torch.round(W * (bound / m))
    Wq = Wq - Wq.mean(dim=0, keepdim=True)
    return torch.round(Wq)


def quantize_exact(W: torch.Tensor, bound: int) -> torch.Tensor:
    """量化到整数且 **列和严格为零**（W 形状 ``(d, n_out)``，每列是该类的权重）。

    做法：先全局定标 + 减均值 + 取整，再逐列把残余列和 r 用 r 次 ±1 修掉。
    修正时对正项减 1 / 对负项加 1，两者都朝 0 方向走，**因此不会突破 |W|<=bound**。
    """
    m = W.abs().max()
    if m <= 0:
        return W
    Wq = torch.round((W - W.mean(dim=0, keepdim=True)) * (bound / m))
    Wq = Wq.clone()
    for c in range(Wq.shape[1]):
        col = Wq[:, c]
        r = int(col.sum().item())
        if r > 0:
            idx = torch.argsort(col, descending=True)[:r]
            col[idx] -= 1
        elif r < 0:
            idx = torch.argsort(col)[:(-r)]
            col[idx] += 1
    return Wq


@torch.no_grad()
def evaluate(Xte, yte, W, mu, n_out):
    return float((((Xte - mu) @ W).argmax(1) == yte).float().mean())


def cv_zero_sum(X, y, n_out, bounds, lams, folds=5, seed=0):
    """5 折 CV：每个折内拟合，逐 bound 累计测试精度。"""
    n = X.shape[0]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    acc = {f"lam{lam}": {b: [] for b in bounds} for lam in lams}
    for i in range(folds):
        te = perm[i * n // folds:(i + 1) * n // folds]
        trn = torch.cat([perm[:i * n // folds], perm[(i + 1) * n // folds:]])
        Y = torch.nn.functional.one_hot(y[trn].long(), n_out).float()
        for lam in lams:
            W, mu = fit_zero_sum(X[trn], Y, lam)
            for b in bounds:
                Wb = W if b == 0 else quantize(W, b)
                acc[f"lam{lam}"][b].append(evaluate(X[te], y[te], Wb, mu, n_out))
    return {k: {b: sum(v) / len(v) for b, v in d.items()} for k, d in acc.items()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="10 × n_hidden 零和整数读出头的架构上限")
    p.add_argument("--n_hidden", type=int, nargs="+", default=[1024])
    p.add_argument("--bounds", type=int, nargs="+", default=[0, 2, 4, 8, 16, 32, 64, 128],
                   help="0 表示不量化（自由 float，但仍零和）")
    p.add_argument("--lams", type=float, nargs="+", default=[1e-3, 1e-1])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default="runs/agg_iter/readout_cap.json")
    args = p.parse_args(argv)

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)

    rows = []
    for n_hid in args.n_hidden:
        from snn_cuda.experiments.ceiling import build_cfg
        from snn_cuda.tccrp import TCCRPTrainer
        trainer = TCCRPTrainer(build_cfg(args, n_hid))
        t0 = time.time()
        f_tr, _v, _g, y_tr = collect_features(trainer, loaders["train"], args.max_train - 1000)
        f_tr = f_tr.float()
        y_tr = y_tr.long()
        print(f"\nn_hidden={n_hid}  特征 {tuple(f_tr.shape)}  "
              f"（提取 {time.time()-t0:.0f}s）", flush=True)
        res = cv_zero_sum(f_tr, y_tr, 10, args.bounds, args.lams, args.folds)
        for lam in args.lams:
            line = "  ".join(f"B={b if b else '∞'}:{res[f'lam{lam}'][b]:.4f}"
                             for b in args.bounds)
            print(f"  λ={lam:<6} {line}", flush=True)
        rows.append({"n_hidden": n_hid, "results": res,
                     "seconds": round(time.time() - t0, 1)})
        del trainer, f_tr, y_tr
        torch.cuda.empty_cache()

    print("\n" + "=" * 96)
    print("架构上限：10 个输出神经元 × n_hidden 条输入线，权重为带符号整数且行和为零")
    print(f"{'隐藏层':<8}{'λ':<8}" + "".join(f"{('B='+str(b)) if b else 'B=∞':>10}"
                                             for b in args.bounds))
    for r in rows:
        for lam in args.lams:
            print(f"{r['n_hidden']:<8}{lam:<8}" + "".join(
                f"{r['results'][f'lam{lam}'][b]:>10.4f}" for b in args.bounds))
    print("\n对照：TC-CRP 守恒整数转移实测 = 0.6903 ± 0.0034（§6.47.6，隐藏层 1024、K=1）")
    print("对照：自由 float 带截距读出 = 0.8898（§6.34 的 f，隐藏层 1024，无零和约束）")

    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "rows": rows}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
