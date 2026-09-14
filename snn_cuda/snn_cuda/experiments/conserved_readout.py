"""守恒整数读出：整数首脉冲特征 + 零和整数权重 + argmax 判决，**全整数运算**。

动机（承接 §6.48/§6.49）
------------------------
§6.48 证明：把判决换成 argmax 线性得分就能到 0.87–0.89，且零和（S2）与整数粒度几乎免费。
§6.49 证明代价是 S3/S5——但那个结论**只对「闭式解」成立**。

关键区分：**S3 管的是"突触权重怎么被更新"（守恒 ±1 配对转移），
并不管"用什么判决"**。而感知机式更新恰好就是「一处 +1、一处 −1」——
与 TC-CRP 的转移算子**同形**，只是配对的**依据**不同
（原版依据"时间名次竞争"，本例依据"得分边际违例"）。

本脚本因此构造一个**全部为整数运算**的读出级：

  * 输入：隐藏层首脉冲时刻 $f_j\\in[0,T]$（整数）；
  * **每线整数基准** $m_j$（= 训练集上该线首脉冲时刻的均值取整，一次性算出、不学习），
    特征 $\\tilde x_j=f_j-m_j$（整数）。零和行约束下得分对**任意常数**平移不变，
    但**逐线**平移不等价——$m_j$ 正是补回那个自由度，且它只是一个延迟常数，STA 友好；
  * 权重 $W$（10×1024）**带符号整数、每行和恒为 0、$\\lvert W\\rvert\\le B$**；
  * 得分 $s_i=\\sum_j W_{ij}\\tilde x_j$——**纯整数点积**（计数器 + 比较器，无浮点）；
  * 判决 $\\arg\\max_i s_i$。

于是 S2 保留、整数保留、"无浮点乘加"这条 S5 的要求也保留。
改动的只有 S1 的**仲裁方式**（从"谁先发放"变成"谁得分高"）。

本脚本只做一件事：**测这个读出格式的上界**（闭式约束最小二乘 + 量化）。
上界够高才值得为它写守恒转移的学习规则（见下一脚本 `conserved_learn.py`）。

用法：
    python -m snn_cuda.experiments.conserved_readout --n_hidden 1024 --bounds 4 8 16 24 32
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.experiments.ceiling import build_cfg, collect_features
from snn_cuda.experiments.readout_cap import quantize_exact
from snn_cuda.tccrp import TCCRPTrainer


def zero_sum_solve(Xc: torch.Tensor, Y: torch.Tensor, lam: float) -> torch.Tensor:
    """零和约束下的岭回归：min ||Xc W - Y||^2 + lam||W||^2  s.t. 1^T W = 0.

    用正交补基 $Z$（$d\\times(d-1)$，$Z^\\top Z=I$、$\\mathbf 1^\\top Z=0$）参数化 $W=Zu$，
    解 $u=(Z^\\top X_c^\\top X_c Z+\\lambda I)^{-1}Z^\\top X_c^\\top Y$，再回代 $W=Zu$。
    这样零和是**精确**满足的（不是靠数值抵消）。
    """
    d = Xc.shape[1]
    # Householder 构造 1 的正交补基：取 e1 方向反射
    e1 = torch.zeros(d, device=Xc.device)
    e1[0] = 1.0
    u1 = torch.full((d,), 1.0 / d ** 0.5, device=Xc.device)
    v = u1 - e1
    v = v / v.norm()
    Z = torch.eye(d, device=Xc.device) - 2.0 * torch.outer(v, v)
    Z = Z[:, 1:]                       # 第一列对应 1 方向，去掉
    XZ = Xc @ Z
    A = XZ.t() @ XZ + lam * torch.eye(d - 1, device=Xc.device)
    u = torch.linalg.solve(A, XZ.t() @ Y)
    return Z @ u


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="守恒整数读出（整数特征 + 零和整数权重 + argmax）的上界")
    p.add_argument("--dataset", default="mnist")
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--bounds", type=int, nargs="+", default=[4, 8, 16, 24, 32, 0],
                   help="0 = 不量化（实数零和，仅作上界对照）")
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--no_ref", action="store_true",
                   help="不使用每线基准 m_j（m=0）——检验全局统计量是否必要")
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default="runs/agg_iter/conserved_readout.json")
    args = p.parse_args(argv)

    loaders = make_image_loaders(args.dataset, batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    trainer = TCCRPTrainer(build_cfg(args, args.n_hidden))

    t0 = time.time()
    f_tr, _v, _g, y_tr = collect_features(trainer, loaders["train"], args.max_train - 1000)
    f_te, _v2, _g2, y_te = collect_features(trainer, loaders["test"], args.max_test)
    f_tr = f_tr.to(torch.int64)
    f_te = f_te.to(torch.int64)
    y_tr = y_tr.long()
    y_te = y_te.long()
    print(f"特征就绪：train {tuple(f_tr.shape)} test {tuple(f_te.shape)}"
          f"  ({time.time()-t0:.0f}s)", flush=True)

    # 每线整数基准 m_j（只在训练集上算）
    if args.no_ref:
        m = torch.zeros(f_tr.shape[1], dtype=torch.int64)
        print("  --no_ref：不使用每线基准（m=0，全部局部可得）", flush=True)
    else:
        m = f_tr.float().mean(0).round().to(torch.int64)
    Xtr = (f_tr - m).to(torch.float32)
    Xte = (f_te - m).to(torch.float32)
    print(f"每线基准 m 的范围 [{int(m.min())}, {int(m.max())}]，"
          f"特征范围 [{int(Xtr.min())}, {int(Xtr.max())}]", flush=True)

    Y = torch.nn.functional.one_hot(y_tr, 10).float()

    rows = []
    for B in args.bounds:
        W = zero_sum_solve(Xtr, Y, args.lam)
        if B:
            Wq = quantize_exact(W, B)
        else:
            Wq = W
        Wq = Wq.to(torch.int32).to("cpu")
        # W 形状 (n_feat, n_out)：守恒量 = 每个类沿 n_feat 条线的和（sum(0)）
        rowsum = Wq.sum(0)
        assert int(rowsum.abs().max()) == 0, f"零和被破坏: {rowsum}"
        acc = float((((f_te - m).to(torch.int32) @ Wq).argmax(1) == y_te).float().mean())
        rows.append({"bound": B, "acc": acc, "max_abs": int(Wq.abs().max()),
                     "zeros": int((Wq == 0).sum()), "rowsum_ok": True})
        print(f"  B={B if B else '∞':<4} 类内和=0 ✓  max|W|={int(Wq.abs().max()):<4} "
              f"零权重={int((Wq==0).sum()):<6} **argmax 精度={acc:.4f}**", flush=True)

    best = max(rows, key=lambda r: r["acc"])
    print("\n" + "=" * 84)
    print("守恒整数读出（整数特征 + 零和整数权重 + 整数 argmax，无浮点）")
    for r in rows:
        print(f"  |W| <= {r['bound'] if r['bound'] else '∞':<5} → {r['acc']:.4f}")
    print(f"\n最好：|W|<={best['bound'] if best['bound'] else '∞'} → {best['acc']:.4f}")
    print(f"对照：守恒整数**转移**（S1 时间仲裁）实测 0.6903（§6.47.6）")
    print(f"对照：自由 float 带截距读出 0.8898（§6.34）")

    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "rows": rows,
                   "m_min": int(m.min()), "m_max": int(m.max())},
                  fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
