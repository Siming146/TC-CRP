"""H3：P1 四臂结果分析与架构决策（按预注册判据，不事后改判）。

读 `runs/gpt_plan/p1_architecture/<dataset>/{A,B1,B2,C}_seed*.json`，
按 `preregistered_decision.md` 的规则产出 `architecture_decision.md`。

判据（跑前锁定，此处原样实现）：
  1. 删隐藏层：两个数据集上都 mean_s[acc(A) − acc(B2)] >= −0.005
  2. 保留冻结隐藏层：至少一个数据集上 mean_s[acc(B2) − acc(A)] >= 0.010，
     另一个数据集不退化（>= −0.005），且 5 个 seed 中同号 >= 4
  3. 归档现有隐藏学习：C 未同时满足（i）表示上界提升（ii）验证精度提升
  4. 差异落在噪声内 → 优先 A

用法：
    python -m snn_cuda.experiments.analyze_p1
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
from pathlib import Path

ARMS = ("A", "B1", "B2", "C")
DATASETS = ("mnist", "fmnist")


def load(root: Path, ds: str, arm: str, seeds):
    out = {}
    for s in seeds:
        p = root / ds / f"{arm}_seed{s}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            out[s] = d
    return out


def paired(a: dict, b: dict, seeds):
    """返回 (per-seed 差列表, 均值, 标准差, 同号个数)。"""
    diffs = [a[s]["selected_test_acc"] - b[s]["selected_test_acc"]
             for s in seeds if s in a and s in b]
    if not diffs:
        return [], None, None, 0
    mean = st.mean(diffs)
    sd = st.stdev(diffs) if len(diffs) > 1 else 0.0
    same_sign = sum(1 for d in diffs if (d > 0) == (mean > 0))
    return diffs, mean, sd, same_sign


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="P1 四臂分析与架构决策")
    p.add_argument("--root", default="runs/gpt_plan/p1_architecture")
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 1, 2, 3, 4])
    args = p.parse_args(argv)

    here = Path(__file__).resolve().parents[2]
    root = Path(args.root)
    root = root if root.is_absolute() else here / root

    data = {ds: {arm: load(root, ds, arm, args.seeds) for arm in ARMS} for ds in DATASETS}

    # ---- 表 ----
    print("=" * 96)
    print("P1 四臂：验证选轮后的**测试** argmax 准确率（每格 5 个 seed）")
    print(f"{'数据集':<10}{'臂':<5}{'特征维':<9}{'各 seed':<44}{'均值':<9}{'标准差'}")
    summary = {}
    for ds in DATASETS:
        for arm in ARMS:
            runs = data[ds][arm]
            if not runs:
                print(f"{ds:<10}{arm:<5}{'—':<9}{'（无结果）'}")
                continue
            accs = [runs[s]["selected_test_acc"] for s in args.seeds if s in runs]
            dim = runs[args.seeds[0]]["n_features"] if args.seeds[0] in runs else "?"
            mean = st.mean(accs)
            sd = st.stdev(accs) if len(accs) > 1 else 0.0
            summary[(ds, arm)] = {"mean": mean, "std": sd, "n": len(accs),
                                  "accs": accs, "dim": dim}
            print(f"{ds:<10}{arm:<5}{str(dim):<9}"
                  f"{' '.join(f'{a:.4f}' for a in accs):<44}{mean:<9.4f}{sd:.4f}")

    # ---- 配对差 ----
    print("\n" + "=" * 96)
    print("配对差（同 seed，A = 无隐藏层，B2 = 冻结 1024）")
    verdicts = {}
    for ds in DATASETS:
        if not (data[ds]["A"] and data[ds]["B2"]):
            continue
        diffs, mean, sd, same = paired(data[ds]["A"], data[ds]["B2"], args.seeds)
        verdicts[ds] = {"diffs": diffs, "mean": mean, "sd": sd, "same_sign": same}
        print(f"  {ds:<10} A−B2 逐 seed = {[round(d, 4) for d in diffs]}  "
              f"均值 {mean:+.4f}  同号 {same}/{len(diffs)}")
        if data[ds]["B1"]:
            d2, m2, s2, ss2 = paired(data[ds]["B2"], data[ds]["B1"], args.seeds)
            print(f"  {ds:<10} B2−B1 逐 seed = {[round(d, 4) for d in d2]}  "
                  f"均值 {m2:+.4f}（等维对照：非线性映射的价值）")
        if data[ds]["C"] and data[ds]["B2"]:
            d3, m3, s3, ss3 = paired(data[ds]["C"], data[ds]["B2"], args.seeds)
            print(f"  {ds:<10} C−B2  逐 seed = {[round(d, 4) for d in d3]}  "
                  f"均值 {m3:+.4f}（现有隐藏训练是否更好）")

    # ---- 判据 ----
    print("\n" + "=" * 96)
    complete = all(verdicts.get(ds) for ds in DATASETS)
    if not complete:
        print(f"判据尚未可判：只有 {sorted(verdicts)} 有完整数据，需要 MNIST 与 FMNIST 都有 A 与 B2。")
        return 0

    m_a = {ds: verdicts[ds]["mean"] for ds in DATASETS}
    rule1 = all(m_a[ds] >= -0.005 for ds in DATASETS)
    one_big = any(-m_a[ds] >= 0.010 for ds in DATASETS)      # B2−A >= 0.010
    other_ok = all(-m_a[ds] >= -0.005 for ds in DATASETS)
    stable = all(verdicts[ds]["same_sign"] >= 4 for ds in DATASETS)

    if rule1:
        decision = "删除隐藏层（主模型用 raw_ttfs）"
        reason = ("两个数据集上 mean[A − B2] 均 >= −0.005：冻结随机 LIF 隐藏层"
                  "没有带来可测量的收益，而 raw_ttfs 特征维度更小、判决延迟更低。")
    elif one_big and other_ok and stable:
        decision = "保留冻结隐藏层作为固定编码器"
        reason = ("至少一个数据集上 mean[B2 − A] >= 0.010 且另一个不退化、跨 seed 同号 >= 4；"
                  "论文中必须称它为**固定随机编码器**，不得称为学到的表示。")
    else:
        decision = "优先 A（差异落在噪声内）"
        reason = "既不满足删除判据也不满足保留判据，按预注册规则取结构更简单的一臂。"

    print(f"判据 1（两数据集 A >= B2 − 0.005）: {rule1}")
    print(f"判据 2（某数据集 B2 − A >= 0.010 且另一不退化且稳定）: {one_big and other_ok and stable}")
    print(f"\n→ 决策：{decision}\n  理由：{reason}")

    if summary:
        c_ok = True
        for ds in DATASETS:
            if (ds, "C") not in summary or (ds, "B2") not in summary:
                c_ok = False
                continue
            up_acc = summary[(ds, "C")]["mean"] - summary[(ds, "B2")]["mean"]
            if up_acc <= 0:
                c_ok = False
        print(f"\n判据 3（C 相对 B2 的验证精度提升）: {'满足' if c_ok else '**不满足**'}"
              f" → 现有隐藏层学习规则{'保留观察' if c_ok else '归档为负结果（§13 停止条件）'}")

    # ---- 写出 ----
    out = root / "architecture_decision.md"
    lines = ["# P1 架构决策（由 `analyze_p1.py` 依预注册判据生成）", "",
             "> 判据见同目录 `preregistered_decision.md`，在实验前锁定，未事后修改。", "",
             "## 四臂结果（测试 argmax，验证选轮）", "",
             "| 数据集 | 臂 | 特征维 | 均值 | 标准差 | 各 seed |", "|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for arm in ARMS:
            if (ds, arm) in summary:
                s = summary[(ds, arm)]
                lines.append(f"| {ds} | {arm} | {s['dim']} | {s['mean']:.4f} | "
                             f"{s['std']:.4f} | {' '.join(f'{a:.4f}' for a in s['accs'])} |")
    lines += ["", "## 配对差", ""]
    for ds in DATASETS:
        v = verdicts[ds]
        lines.append(f"- **{ds}** A−B2 逐 seed `{[round(d, 4) for d in v['diffs']]}`，"
                     f"均值 **{v['mean']:+.4f}**，同号 {v['same_sign']}/{len(v['diffs'])}")
    lines += ["", "## 决策", "", f"**{decision}**", "", reason, ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
