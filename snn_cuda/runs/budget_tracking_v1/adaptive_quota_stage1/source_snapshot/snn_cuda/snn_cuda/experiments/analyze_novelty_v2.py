"""汇总 novelty_v2 的 A–F / N1 对照，写出 SUMMARY.json 与 SUMMARY.md。"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "novelty_v2"
METHODS = ("A", "B", "C", "D", "E", "F", "N1")
DATASETS = ("mnist", "fmnist")
SEEDS = (2026, 1, 2, 3, 4)
T_CRIT_N5 = 2.776445105  # Student t, df=4, two-sided 95%
MIN_DIFF = 0.005


def load_run(method, dataset, seed):
    path = OUT / method / dataset / f"seed_{seed}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def mean_std(xs):
    n = len(xs)
    mu = sum(xs) / n
    if n < 2:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in xs) / (n - 1)
    return mu, math.sqrt(var)


def t_interval(xs):
    mu, sd = mean_std(xs)
    n = len(xs)
    half = T_CRIT_N5 * sd / math.sqrt(n)
    return mu, sd, mu - half, mu + half


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    return t_interval(d)


def fmt_row(vals):
    mu, sd, lo, hi = t_interval(vals)
    seeds = " / ".join(f"{v:.4f}" for v in vals)
    return seeds, f"{mu:.6f}", f"{sd:.6f}", f"[{lo:.6f}, {hi:.6f}]"


def label_acc_advantage(diff_lo, diff_hi, name):
    """预先锁定：精度优势需区间下界 > 0.005；非劣需下界 > -0.005。"""
    if diff_lo > MIN_DIFF:
        return "支持", f"{name} 配对差 95% 区间下界高于 +{MIN_DIFF}"
    if diff_hi < -MIN_DIFF:
        return "不支持", f"{name} 配对差 95% 区间上界低于 -{MIN_DIFF}"
    if diff_lo > -MIN_DIFF and diff_hi >= 0:
        return "有限支持", f"{name} 未跨过最小有意义差异；区间下界 > -{MIN_DIFF}"
    return "不确定", f"{name} 区间跨零或未达预先阈值"


def _cm_get(c, *keys):
    for k in keys:
        if k in c:
            return abs(float(c[k]))
    return None


def common_mode_status(method, cms):
    """A/C/D 应对公共偏移近似抵消；B/E/N1 一般不抵消。"""
    del method
    pubs, negs, partials, singles = [], [], [], []
    for c in cms:
        trio = [_cm_get(c, a, b) for a, b in (("1.0", "1"), ("10.0", "10"), ("100.0", "100"))]
        trio = [x for x in trio if x is not None]
        pubs.append(max(trio) if trio else 9e9)
        negs.append(_cm_get(c, "neg_control_break_row0_c10") or 0.0)
        partials.append(_cm_get(c, "partial_half_c10") or 0.0)
        singles.append(_cm_get(c, "single_channel_c10") or 0.0)
    pub = max(pubs) if pubs else None
    return {
        "public_max_abs": pub,
        "neg_control_min": min(negs) if negs else None,
        "partial_half_c10_max": max(partials) if partials else None,
        "single_channel_c10_max": max(singles) if singles else None,
        "public_cancel": pub is not None and pub < 1e-3,
    }


def main():
    table = {}
    missing = []
    for ds in DATASETS:
        table[ds] = {}
        for m in METHODS:
            accs, seconds, rowsums, cms = [], [], [], []
            for s in SEEDS:
                run = load_run(m, ds, s)
                if run is None:
                    missing.append(f"{m}/{ds}/seed_{s}")
                    continue
                accs.append(float(run["selected_test_acc"]))
                seconds.append(float(run.get("train_seconds", 0)))
                rowsums.append(float(run.get("rowsum_max_abs", 0)))
                cms.append(run.get("common_mode") or {})
            if len(accs) != 5:
                table[ds][m] = {"n": len(accs), "accs": accs}
                continue
            mu, sd, lo, hi = t_interval(accs)
            table[ds][m] = {
                "accs": accs,
                "mean": mu,
                "sample_std": sd,
                "t95": [lo, hi],
                "train_seconds_mean": mean_std(seconds)[0],
                "rowsum_max_abs_mean": mean_std(rowsums)[0],
                "common_mode": common_mode_status(m, cms),
            }

    paired_out = {}
    for ds in DATASETS:
        paired_out[ds] = {}
        if "A" not in table[ds] or len(table[ds]["A"].get("accs") or []) != 5:
            continue
        a = table[ds]["A"]["accs"]
        for m in METHODS:
            if m == "A":
                continue
            if len(table[ds].get(m, {}).get("accs") or []) != 5:
                continue
            mu, sd, lo, hi = paired(a, table[ds][m]["accs"])
            status, reason = label_acc_advantage(lo, hi, f"A−{m}")
            paired_out[ds][f"A-{m}"] = {
                "mean": mu, "sample_std": sd, "t95": [lo, hi],
                "status": status, "reason": reason,
            }

    summary = {
        "plan_version": "gpt_plan.md-2026-09-15-V2",
        "gate": "conditional-go",
        "min_meaningful_diff": MIN_DIFF,
        "missing": missing,
        "by_dataset": table,
        "paired_A_minus": paired_out,
        "cost_claim_rule": "only if A is accuracy-noninferior and some cost metric improves >=20%",
    }
    (OUT / "SUMMARY.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# novelty_v2 自动汇总",
        "",
        "计划版本：gpt_plan.md 2026-09-15 V2。关卡：conditional-go。",
        "判决：得分唯一最大 argmax。特征：raw_ttfs。种子：2026, 1, 2, 3, 4。",
        "区间为学生 t、df=4、双侧 95%，只覆盖本协议的训练/划分/顺序随机性。",
        f"预先最小有意义差异：{MIN_DIFF}。",
        "",
        "## 同遍历预算测试准确率",
        "",
    ]
    for ds in DATASETS:
        lines += [f"### {ds}", "",
                  "| 方法 | seed 2026 / 1 / 2 / 3 / 4 | 均值 | 样本标准差 | t 区间 |",
                  "|---|---|---|---|---|"]
        for m in METHODS:
            rec = table[ds].get(m, {})
            accs = rec.get("accs") or []
            if len(accs) != 5:
                lines.append(f"| {m} | 缺失 {5-len(accs)} 个种子 | — | — | — |")
                continue
            seeds, mu, sd, iv = fmt_row(accs)
            mark = "**" if m == "A" else ""
            lines.append(f"| {mark}{m}{mark} | {seeds} | {mark}{mu}{mark} | {sd} | {iv} |")
        lines.append("")
        lines.append("配对差（A 减对照）：")
        lines.append("")
        lines.append("| 对照 | 均值差 | t 区间 | 标签 |")
        lines.append("|---|---|---|---|")
        for key, rec in paired_out.get(ds, {}).items():
            lo, hi = rec["t95"]
            lines.append(
                f"| {key} | {rec['mean']:.6f} | [{lo:.6f}, {hi:.6f}] | {rec['status']} |")
        lines.append("")
        lines.append("训练墙钟均值（秒）与行和：")
        lines.append("")
        lines.append("| 方法 | 训练秒 | 行和绝对值最大（均值） | 公共偏移最大残差 |")
        lines.append("|---|---|---|---|")
        for m in METHODS:
            rec = table[ds].get(m, {})
            if "train_seconds_mean" not in rec:
                continue
            cm = rec.get("common_mode") or {}
            lines.append(
                f"| {m} | {rec['train_seconds_mean']:.1f} | {rec['rowsum_max_abs_mean']:.6g} | "
                f"{cm.get('public_max_abs')} |")
        lines.append("")
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'SUMMARY.json'} missing={missing}")
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())
