"""把「最优零和整数权重」注入输出层，在 S1 首脉冲仲裁下实测。

背景
----
`readout_cap.py` 已证明：固定「10 个输出神经元 × 1024 条输入线、带符号整数、行和为零」
这个约束、只把权重换成闭式最优解，**argmax 线性判决**能到 0.8709（|W|≤4）/ 0.8902（实数）。
而守恒整数转移实测只有 0.6903（§6.47.6）。所以缺口的载体是**权重矩阵本身**。

但 `readout_cap.py` 的判决是 **argmax 线性得分**，而 TC-CRP 的判决是 **S1 的首脉冲仲裁**
（哪个输出神经元先发放，谁赢）。两者不是同一个判决函数。本脚本补上这一步：

  同一份权重 W、同一套冻结隐藏层，**换判决规则**，看差多少。

三种口径
--------
  * `linear`：argmax of $(f-\bar f)W$（`readout_cap.py` 的口径，动态权重的对照）
  * `strict`：把 W 注入 `output.mu` 后走真实前向，**严格 TTFS**（首脉冲唯一仲裁，
    静默与并列算错）——这是 S1 的完整口径
  * `count` ：同一前向的**计数优先**口径（类内计数优先、并列用最早时刻打破）

权重注入的同构性
----------------
`ConservedIntegerLayer.mu` 形状 `(n_out, n_in)` = `(10, 1024)`，**行和为零**；
本脚本拟合的 `W` 形状 `(1024, 10)`，**列和为零**。故 `mu = Wᵀ` 恰好同构，
零和约束一一对应。注入后必须清掉 `_w_t` 缓存并把 `mu_max` 设为量化上界，
否则审计与前向会用旧值。

**诚实标注**：这条 W 是**为首脉冲线性读出拟合**的，不是为时间判决拟合的
（输出神经元看到的是完整脉冲串 + 电导衰减，不只是首脉冲时刻）。
因此 `strict` 这一行是「首脉冲最优矩阵在时间判决下的表现」，
**不是**时间判决本身的架构上限——后者的严格上界需要针对时间判决做优化，本脚本不做。

用法：
    python -m snn_cuda.experiments.inject_readout --n_hidden 1024 --bounds 4 16 64 256
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from snn_cuda.data import make_image_loaders
from snn_cuda.experiments.ceiling import build_cfg, collect_features
from snn_cuda.experiments.readout_cap import fit_zero_sum, quantize
from snn_cuda.experiments.width_sweep import count_first_acc, strict_first_acc
from snn_cuda.tccrp import TCCRPTrainer


@torch.no_grad()
def run_forward(trainer, loader, limit):
    """标准前向（用当前注入的 output 权重），收集类级读数。"""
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


def inject(trainer, W: torch.Tensor, mu_max: int) -> dict:
    """把 (n_feat, n_out) 的整数权重按 mu = Wᵀ 注入输出层。"""
    layer = trainer.output
    mu = W.t().contiguous().to(torch.int32).to(trainer.device)
    assert mu.shape == layer.mu.shape, f"{tuple(mu.shape)} vs {tuple(layer.mu.shape)}"
    layer.mu.copy_(mu)
    layer._w_t = None                      # 清缓存，否则前向仍用旧权重
    layer.mu_max = int(mu_max)             # 审计与守恒转移的边界
    return layer.audit()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="最优零和整数权重注入输出层后的 S1 实测")
    p.add_argument("--n_hidden", type=int, default=1024)
    p.add_argument("--bounds", type=int, nargs="+", default=[4, 16, 64, 256],
                   help="整数幅值上界；内核要求整数权重，故 B>=1")
    p.add_argument("--lam", type=float, default=1e-3)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--max_test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--v_th", type=int, default=24)
    p.add_argument("--v_th_hidden", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default="runs/agg_iter/inject_readout.json")
    args = p.parse_args(argv)

    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    cfg = build_cfg(args, args.n_hidden)
    trainer = TCCRPTrainer(cfg)

    print(f"隐藏层 {args.n_hidden}，输出层形状 {tuple(trainer.output.mu.shape)}"
          f"（每类 1 神经元，K={cfg.k_per_class}）", flush=True)

    t0 = time.time()
    f_tr, _v, _g, y_tr = collect_features(trainer, loaders["train"], args.max_train - 1000)
    f_te, _v2, _g2, y_te = collect_features(trainer, loaders["test"], args.max_test)
    f_tr, f_te = f_tr.float(), f_te.float()
    y_tr, y_te = y_tr.long(), y_te.long()
    print(f"  特征就绪：train {tuple(f_tr.shape)}  test {tuple(f_te.shape)}"
          f"  ({time.time()-t0:.0f}s)", flush=True)

    # 初始（随机守恒权重）的严格精度，作为注入前的基线
    f0, c0, y0 = run_forward(trainer, loaders["test"], args.max_test)
    base_strict = strict_first_acc(f0, y0, 10, 1, cfg.t_max)
    print(f"  注入前（随机守恒权重）严格 TTFS = {base_strict:.4f}", flush=True)

    # 闭式零和读出头（中心化 + 无截距 → 行和自动为零，见 readout_cap.py 的推导）
    #
    # **符号约定**（本脚本最关键的一处）：线性读出的得分是 $s_i=\sum_j w_{ij}(f_j-\bar f_j)$，
    # 其中 $f$ 是首脉冲**时刻**（越大越晚）。要判「该类响应早」，最优解会在
    # 该类响应早的线上给出**负**权重。而时间判决里 ``g += w``，需要**正**权重
    # 才能让输出神经元早越阈。两者符号相反，故必须分别注入 W 与 −W 各测一次。
    # 拟合在 $-f$（"早"分数）上等价于用 $-W$，且零和性保持（$\sum(-w)=-\sum w=0$）。
    Y = torch.nn.functional.one_hot(y_tr, 10).float()
    W_late, mu = fit_zero_sum(f_tr, Y, args.lam)      # 分数用 +f（越大越晚）
    W_early = -W_late                                  # 等价于分数用 −f（越大越早）

    rows = []
    for sign, W in (("late", W_late), ("early", W_early)):
        for B in args.bounds:
            if B <= 0:
                raise ValueError("内核权重必须是整数，B 必须 >= 1")
            Wq = quantize(W, B).to(torch.int32)
            lin = float((((f_te - mu) @ Wq.float()).argmax(1) == y_te).float().mean())
            audit = inject(trainer, Wq, B)
            f1, c1, y1 = run_forward(trainer, loaders["test"], args.max_test)
            sf = strict_first_acc(f1, y1, 10, 1, cfg.t_max)
            cf = count_first_acc(f1, c1, y1, 10, 1, cfg.t_max)
            rows.append({"sign": sign, "bound": B, "linear": lin, "strict": sf,
                         "count": cf, "audit": audit,
                         "max_abs": int(Wq.abs().max().item())})
            print(f"  符号={sign:<5} B={B:<4} 行和违约={audit['violating_rows']:<3} "
                  f"max|W|={audit['max_abs_mu']:<4} | 线性 argmax={lin:.4f}  "
                  f"**严格 TTFS={sf:.4f}**  计数={cf:.4f}", flush=True)

    print("\n" + "=" * 96)
    print(f"{'符号':<7}{'|W|上界':<10}{'线性 argmax':>14}{'严格 TTFS (S1)':>18}{'计数优先':>12}")
    for r in rows:
        print(f"{r['sign']:<7}{r['bound']:<10}{r['linear']:>14.4f}"
              f"{r['strict']:>18.4f}{r['count']:>12.4f}")
    print(f"\n对照：守恒整数转移实测 0.6903（§6.47.6）；自由 float 带截距读出 0.8898（§6.34）")
    print(f"对照：注入前随机守恒权重 {base_strict:.4f}")

    here = os.path.dirname(os.path.abspath(__file__))
    path = args.out if os.path.isabs(args.out) else os.path.abspath(
        os.path.join(here, "..", "..", args.out))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "base_strict": base_strict,
                   "rows": rows}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
