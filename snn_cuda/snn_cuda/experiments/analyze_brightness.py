"""T9 实验 B 的报告生成器（`gpt_plan.md` §9 P4.1）。

读 `runs/gpt_plan/t9_brightness/*.json`，按 §P4.1 的要求出表：

* clean accuracy 与各扰动的 perturbed accuracy（含 95% 置信区间与跨 seed 标准差）；
* 名次一致率（完整排名一致比例、top-1 一致比例）与 Kendall $\\tau_a$；
* **匹配的逐 seed 配对差**（同 seed 相减），并明确标注用的是哪一种初始化：
  `native` 回答"哪种方案好"，`zeros` 回答"零和约束本身值多少"——两者不可混读。

用法：
    python -m snn_cuda.experiments.analyze_brightness
    python -m snn_cuda.experiments.analyze_brightness --out runs/gpt_plan/t9_brightness/REPORT.md
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ORDER = ("clean", "offset_+40", "offset_-40", "scale_x0.5", "scale_x1.5", "crop_4")


def load(pattern):
    out = []
    for p in sorted(glob.glob(pattern)):
        try:
            out.append(json.loads(Path(p).read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def by_regime(doc):
    g = defaultdict(list)
    for r in doc["results"].values():
        g[r["regime"]].append(r)
    return g


def paired(a, b, cond):
    """逐 seed 配对差（同 seed 相减）。"""
    ai = {r["seed"]: r["conditions"][cond]["acc"] for r in a}
    bi = {r["seed"]: r["conditions"][cond]["acc"] for r in b}
    keys = sorted(set(ai) & set(bi))
    if not keys:
        return None
    diffs = [ai[k] - bi[k] for k in keys]
    return {"n": len(diffs), "mean": st.mean(diffs), "diffs": [round(x, 4) for x in diffs],
            "same_sign": sum(1 for x in diffs if (x > 0) == (st.mean(diffs) > 0))}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="T9-B 亮度鲁棒性报告")
    p.add_argument("--pattern", default="runs/gpt_plan/t9_brightness/*.json")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    docs = load(args.pattern)
    if not docs:
        print("没有找到 T9-B 的 JSON")
        return 1

    L = ["# T9 实验 B：语义级亮度鲁棒性（`analyze_brightness.py` 生成）", "",
         "> 像素域扰动在**编码之前**施加，改变的是\"哪些线在哪个时刻放电\"，",
         "> 即改变编码本身。这与 §6.60（实验 A）的**编码后共模事件**是两回事，",
         "> 二者的结论**不得互相引用**（§9 P4.1）。", "",
         "> 初始化的读法：`native` = 各体制的自然初始化（比较\"作为整套方案的体制\"）；",
         "> `zeros` = 全零初始化（只有 zero_sum 与 unconstrained 非退化，是**单变量对照**）。", ""]

    for doc in docs:
        a = doc.get("args", {})
        init = a.get("init", "native")
        ds = a.get("dataset", "?")
        tc = a.get("train_conditions", "?")
        seeds = doc.get("seeds", [])
        g = by_regime(doc)
        conds = [c for c in ORDER if c in next(iter(g.values()))[0]["conditions"]]

        L += [f"## {ds} · init=`{init}` · train_conditions=`{tc}` · seeds={seeds}", "",
              f"（commit `{(doc.get('git_commit') or '?')[:8]}`，特征源 "
              f"`{doc.get('feature_source')}`，隐藏层冻结={doc.get('hidden_frozen')}）", "",
              "### 准确率（跨 seed 均值 ± 标准差；括号内为单次运行的 95% CI 半径）", "",
              "| 体制 | " + " | ".join(conds) + " |",
              "|---" * (len(conds) + 1) + "|"]
        for regime in ("zero_sum", "positive", "unconstrained",
                       "no_conservation", "project_zero_sum"):
            rows = g.get(regime)
            if not rows:
                continue
            cells = []
            for c in conds:
                accs = [r["conditions"][c]["acc"] for r in rows]
                sd = st.stdev(accs) if len(accs) > 1 else 0.0
                ci = st.mean([r["conditions"][c]["ci95"] for r in rows])
                cells.append(f"{st.mean(accs):.4f} ± {sd:.4f} ({ci:.4f})")
            L.append(f"| `{regime}` | " + " | ".join(cells) + " |")

        L += ["", "### 名次一致率（同一模型，clean vs 扰动）", "",
              "| 体制 | 指标 | " + " | ".join(c for c in conds if c != "clean") + " |",
              "|---" * (len(conds)) + "|"]
        for regime, rows in g.items():
            for metric, label in (("ranking_identical", "完整排名一致"),
                                  ("top1_agree", "top-1 一致"),
                                  ("kendall_tau_a", "Kendall $\\tau_a$")):
                vals = []
                for c in conds:
                    if c == "clean":
                        continue
                    vs = [r["conditions"][c].get(metric) for r in rows]
                    vs = [v for v in vs if v is not None]
                    vals.append(f"{st.mean(vs):.3f}" if vs else "—")
                L.append(f"| `{regime}` | {label} | " + " | ".join(vals) + " |")

        L += ["", "### 配对差（同 seed 相减，逐条件）", ""]
        zs, un = g.get("zero_sum"), g.get("unconstrained")
        if zs and un:
            L.append("`zero_sum − unconstrained`（同初始化下\"零和约束值多少\"）：")
            L.append("")
            L.append("| 条件 | 均值 | 逐 seed | 同号 |")
            L.append("|---|---|---|---|")
            for c in conds:
                d = paired(zs, un, c)
                if d:
                    L.append(f"| {c} | **{d['mean']:+.4f}** | `{d['diffs']}` | "
                             f"{d['same_sign']}/{d['n']} |")
        pos = g.get("positive")
        if zs and pos:
            L.append("")
            L.append("`zero_sum − positive`（**注意初始化不同**，只作参考）：")
            L.append("")
            L.append("| 条件 | 均值 | 逐 seed | 同号 |")
            L.append("|---|---|---|---|")
            for c in conds:
                d = paired(zs, pos, c)
                if d:
                    L.append(f"| {c} | {d['mean']:+.4f} | `{d['diffs']}` | "
                             f"{d['same_sign']}/{d['n']} |")
        L.append("")

    text = "\n".join(L)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"写入 {out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
