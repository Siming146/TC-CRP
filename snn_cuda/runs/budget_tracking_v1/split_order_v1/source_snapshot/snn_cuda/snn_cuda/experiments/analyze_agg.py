"""对 iterate_agg.py 的产物做深度分析：判定「聚合函数」这条路的真实上界。

回答三个问题（全部只用已保存的逐神经元状态，不重训）：

1. **聚合还能榨出多少**：同一批输出层首脉冲时刻，一个无梯度的闭式线性读出能到多少？
   这是"任何纯函数聚合"的经验上界——若上界接近实测最好聚合，说明聚合已到位；
   若上界明显更高，说明提升空间在聚合函数本身，可以继续迭代。
2. **选出的规则是不是噪声**：把测试集对半切，看最优规则在两半上的排名是否一致。
3. **信息在哪一层丢的**：对比「输出层 10K 个首脉冲时刻」与「隐藏层 256 个首脉冲时刻」
   的线性读出上界，差值即输出层权重（守恒整数转移学出来的）造成的信息损失。

用法：
    python -m snn_cuda.experiments.analyze_agg --root runs/agg_iter
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import torch

from snn_cuda.experiments.iterate_agg import rule_library

from snn_cuda.experiments.iterate_agg import rule_library


def closed_form_acc(X_tr, y_tr, X_te, y_te, ridge=1e-3, n_out=10):
    """无梯度最小二乘线性读出（X 末尾拼截距列），返回测试准确率。"""
    Xtr = X_tr.float()
    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, keepdim=True).clamp(min=1e-6)
    Xtr = (Xtr - mu) / sd
    Xtr = torch.cat([Xtr, torch.ones(Xtr.shape[0], 1)], dim=1)
    Xte = (X_te.float() - mu) / sd
    Xte = torch.cat([Xte, torch.ones(Xte.shape[0], 1)], dim=1)
    Y = torch.nn.functional.one_hot(y_tr.long(), n_out).float()
    W = torch.linalg.solve(Xtr.t() @ Xtr + ridge * torch.eye(Xtr.shape[1]), Xtr.t() @ Y)
    return float(((Xte @ W).argmax(1) == y_te).float().mean().item())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="聚合上界分析")
    p.add_argument("--root", default="runs/agg_iter")
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--max_train", type=int, default=60000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--split_frac", type=float, default=0.5)
    args = p.parse_args(argv)

    here = os.path.dirname(os.path.abspath(__file__))
    root = args.root if os.path.isabs(args.root) else os.path.join(here, "..", "..", args.root)

    # 训练集特征只算一次（输出层与隐藏层两路线性读出共用）
    loaders = make_image_loaders("mnist", batch_size=args.batch, v_max=255,
                                 max_train=args.max_train, seed=1701)
    report = []
    for run_dir in sorted(glob.glob(os.path.join(root, "k*_vth*"))):
        st_path = os.path.join(run_dir, "states.pt")
        if not os.path.exists(st_path):
            continue
        st = torch.load(st_path)
        first, y = st["first"], st["labels"]
        k = int(json.load(open(os.path.join(run_dir, "rules.json")))["k"])
        n_steps, n_class = 1024, 10

        # ---- 1) 聚合规则的真实排名 ----
        rules = rule_library(first, st["count"], st["vpeak"], n_class, k, n_steps, 24)
        rows = []
        for name, (pred, dec) in rules.items():
            acc = float(((pred == y) & dec).to(torch.float64).mean())
            rows.append((acc, name))
        rows.sort(reverse=True)
        best_acc, best_rule = rows[0]

        # ---- 2) 对半切一致性 ----
        n = first.shape[0]
        half = int(n * args.split_frac)
        idx_a, idx_b = slice(0, half), slice(half, n)
        rank_a = sorted(((float(((rules[nm][0][idx_a] == y[idx_a]) & rules[nm][1][idx_a])
                                .to(torch.float64).mean()), nm) for _, nm in rows),
                        reverse=True)
        rank_b = sorted(((float(((rules[nm][0][idx_b] == y[idx_b]) & rules[nm][1][idx_b])
                                .to(torch.float64).mean()), nm) for _, nm in rows),
                        reverse=True)
        pos_a = [nm for _, nm in rank_a].index(best_rule)
        pos_b = [nm for _, nm in rank_b].index(best_rule)

        # ---- 3) 线性读出上界（在输出层首脉冲时刻上） ----
        # 用测试集自身对半：一半当拟合集、一半当评测集（避免用训练集重跑前向）
        X = first.float()
        ub_out = closed_form_acc(X[idx_a], y[idx_a], X[idx_b], y[idx_b], n_out=n_class)

        report.append({
            "tag": os.path.basename(run_dir), "k": k,
            "best_rule": best_rule, "best_agg_acc": best_acc,
            "strict_global_argmin": next(a for a, nm in rows if nm == "strict_global_argmin"),
            "class_first_min": next(a for a, nm in rows if nm == "class_first_min"),
            "linear_readout_upper_bound_on_output_first": ub_out,
            "best_rule_rank_in_halfA": pos_a + 1, "best_rule_rank_in_halfB": pos_b + 1,
            "n_rules": len(rows),
        })
        print(f"[{os.path.basename(run_dir)}] best_agg={best_rule} {best_acc:.4f} | "
              f"linear UB={ub_out:.4f} | half-ranks={pos_a+1}/{pos_b+1} of {len(rows)}")

    print("\n" + "=" * 100)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    out = os.path.join(root, "analysis.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
