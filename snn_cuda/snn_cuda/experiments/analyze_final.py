"""T10：统一报告口径（`gpt_plan.md` §10.2）。

把任意一组 run JSON 归并成一张表，字段按 §10.2 的要求组织，并**显式标出
哪些是指标、哪些是机制量、哪些是外部测量的常量**——避免再出现
"把探测上界当成本方法精度"或"把阻塞当能耗"这类混称。

§10.2 要求的清单与来源
----------------------
| 要求 | 来源 |
|---|---|
| 验证选中轮与最终一次测试准确率 | JSON `selected_epoch/selected_val_acc/selected_test_acc` |
| 静默/并列 | 只在严格 TTFS 判决下有定义；本表对 argmax 判决**不报**（标 `—`） |
| argmax 判决延迟与严格 TTFS 判决延迟 | **外部测量**（§6.49：169 → 1024 步），不在 run JSON 里 |
| 特征可解码上界、学习器兑现率 | 上界取自 `CEILINGS` 常量表；兑现率 = 测试/上界 |
| 行和/边界/确定性审计 | `rowsum_max_abs`、`max_abs_weight`、`best_weight_sha256` |
| 成功转移/阻塞/无信号/每样本操作数/墙钟 | `update_stats`、`train_seconds`；操作数标为**未测** |
| 参数量/权重位宽/是否用训练集统计/是否用 Python 浮点 | 由 `n_features`、`max_abs_weight`、`center_mode` 推出 |

用法：
    python -m snn_cuda.experiments.analyze_final --inputs 'runs/gpt_plan/p1_architecture/*/*.json'
    python -m snn_cuda.experiments.analyze_final --inputs '...' --out runs/gpt_plan/final_table.md
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

# 特征可解码上界（**外部常量**，来源见 §6.48 / §6.58）：
# 键 = (dataset, feature_source, n_features)。没有测过的组合一律 None，表里记 `—`，
# **不得**用别的组合的上界顶替。
CEILINGS = {
    ("mnist", "frozen_lif", 1024): 0.8898,      # 自由浮点线性探针（§6.48）
    ("fmnist", "frozen_lif", 1024): 0.7987,     # §6.58.3
    ("mnist", "frozen_lif", 512): 0.8709,
    ("fmnist", "frozen_lif", 512): 0.7673,
}

# 零和整数闭式解的上界（§6.48.2 / §6.53），**同样按特征集分键**——
# 它是"在**这组特征**上求最优零和整数矩阵"的结果，换特征集就不是同一个数。
# 早期版本把 0.8957 显示在 raw_ttfs 行上，那是错的，故改为与 CEILINGS 同键。
CLOSED_FORM = {
    ("mnist", "frozen_lif", 1024): 0.8957,
    ("fmnist", "frozen_lif", 1024): 0.7900,
}

# 判决延迟（步），**外部测量**（§6.49.1）：严格 TTFS 中位 169，argmax 1024
LATENCY = {"strict_ttfs_median_steps": 169, "argmax_steps": 1024}


def load(paths):
    runs = []
    for pat in paths:
        for p in sorted(glob.glob(pat)):
            try:
                d = json.loads(Path(p).read_text(encoding="utf-8"))
            except Exception:
                continue
            d["_path"] = p
            runs.append(d)
    return runs


def bit_width(max_abs: int) -> int:
    """表示 [-max_abs, max_abs] 所需的位宽（含符号位）。"""
    if max_abs <= 0:
        return 0
    return int(math.floor(math.log2(max_abs))) + 2      # +1 符号位，+1 表示幅值本身


def group_key(d):
    """分组键。**必须包含 `bound`**。

    早期版本漏了 `bound`，于是 `--bound 48` 与 `--bound 1e9` 两种配置被并成一组
    （n=10），均值把两种机制完全不同的运行混在了一起——§6.63 正是靠"去上界"
    这个变量得出结论的，混组会直接抹掉它。分组键漏字段是**静默**的：
    表看起来正常，数字却是两种配置的平均。
    """
    a = d.get("args", {})
    return (a.get("dataset", "?"), a.get("feature_source", "?"),
            int(d.get("n_features", a.get("n_hidden", -1))),
            a.get("pairing", "—"), a.get("vote_mode", "?"),
            a.get("center_mode", "?"), a.get("bound", -1))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="T10 统一报告表")
    p.add_argument("--inputs", nargs="+", required=True, help="run JSON 的 glob（可多个）")
    p.add_argument("--out", default=None)
    p.add_argument("--title", default="统一结果表")
    args = p.parse_args(argv)

    runs = load(args.inputs)
    if not runs:
        print("没有找到任何 run JSON")
        return 1

    groups = defaultdict(list)
    for d in runs:
        groups[group_key(d)].append(d)

    lines = [f"# {args.title}", "",
             f"来源：`{'`, `'.join(args.inputs)}`（共 {len(runs)} 个 run）", "",
             "> 本表由 `snn_cuda/experiments/analyze_final.py` 自动生成。",
             "> `静默/并列` 与 `每样本操作数` 对 argmax 判决**未测**，按 §10.2 标 `—`；",
             "> 判决延迟是**外部测量**的常量（§6.49），不是本表算出来的。", "",
             "| 数据集 | 特征源 | d | pairing | vote | center | bound | n | 测试 acc | 标准差 | 选轮 | val acc |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    detail = []
    for key in sorted(groups):
        ds, fs, nf, pairing, vote, center, bnd = key
        rows = groups[key]
        accs = [r["selected_test_acc"] for r in rows]
        vals = [r.get("selected_val_acc", float("nan")) for r in rows]
        eps = [r.get("selected_epoch", -1) for r in rows]
        mean = st.mean(accs)
        sd = st.stdev(accs) if len(accs) > 1 else 0.0
        blabel = "1e9" if isinstance(bnd, int) and bnd > 1000 else str(bnd)
        lines.append(f"| {ds} | {fs} | {nf} | {pairing} | {vote} | {center} | {blabel} | {len(rows)} | "
                     f"**{mean:.4f}** | {sd:.4f} | {st.mean(eps):.1f} | {st.mean(vals):.4f} |")
        ceil = CEILINGS.get((ds, fs, nf))
        detail.append((key, rows, mean, sd, ceil))

    lines += ["", "## 机制量与审计", "",
              "| 数据集 | 特征源 | pairing | 成功转移 | 阻塞 | 阻塞率 | 无信号批 |",
              "|---|---|---|---|---|---|---|"]
    for key, rows, mean, sd, ceil in detail:
        ds, fs, nf, pairing, vote, center, bnd = key
        ap = sum(r.get("update_stats", {}).get("applied", 0) for r in rows)
        bd = sum(r.get("update_stats", {}).get("blocked", 0) for r in rows)
        pr = sum(r.get("update_stats", {}).get("proposed", 0) for r in rows)
        ns = sum(r.get("update_stats", {}).get("no_signal", 0) for r in rows)
        rate = f"{bd / pr:.3f}" if pr else "—"
        lines.append(f"| {ds} | {fs} | {pairing} | {ap:,} | {bd:,} | {rate} | {ns:,} |")

    lines += ["", "## 兑现率与实现代价", "",
              "| 数据集 | 特征源 | pairing | 测试 acc | 特征上界 | 兑现率 | 闭式上界 | 参数量 | 位宽 | 用训练集统计 | Python/浮点承载 | 墙钟(s) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, rows, mean, sd, ceil in detail:
        ds, fs, nf, pairing, vote, center, bnd = key
        realized = f"{mean / ceil:.1%}" if ceil else "—"
        cf = CLOSED_FORM.get((ds, fs, nf))
        params = 10 * nf
        bw = max((int(r.get("max_abs_weight", 0)) for r in rows), default=0)
        secs = st.mean([r.get("total_seconds", float("nan")) for r in rows])
        lines.append(f"| {ds} | {fs} | {pairing} | {mean:.4f} | "
                     f"{ceil if ceil else '—'} | {realized} | {cf if cf else '—'} | "
                     f"{params:,} | {bit_width(bw)} bit | "
                     f"{'是' if center != 'none' else '否'} | 否（纯整数） | {secs:.0f} |")

    lines += ["", "## 确定性审计", "",
              "| 数据集 | 特征源 | pairing | 行和 max\\|·\\| | max\\|W\\| | 权重 sha256 前 12 位（每 run） |",
              "|---|---|---|---|---|---|"]
    for key, rows, mean, sd, ceil in detail:
        ds, fs, nf, pairing, vote, center, bnd = key
        rs = max((int(r.get("rowsum_max_abs", 0)) for r in rows), default=0)
        mw = max((int(r.get("max_abs_weight", 0)) for r in rows), default=0)
        shas = " ".join((r.get("best_weight_sha256") or "?")[:12] for r in rows)
        lines.append(f"| {ds} | {fs} | {pairing} | {rs} | {mw} | {shas} |")

    lines += ["", "## 判决延迟（外部常量，§6.49）", "",
              f"* 严格 TTFS 判决中位延迟：**{LATENCY['strict_ttfs_median_steps']} 步**（有早退）；",
              f"* argmax 判决延迟：**{LATENCY['argmax_steps']} 步**（必须等到窗口结束）；",
              f"* 比值 **{LATENCY['argmax_steps'] / LATENCY['strict_ttfs_median_steps']:.1f}×**。",
              "",
              "> 这两个数字**不在 run JSON 里**，是 §6.49 单独测量的；引用时必须标注来源。", ""]

    text = "\n".join(lines)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"写入 {out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
