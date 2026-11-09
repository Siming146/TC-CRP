"""把 compare_efficiency 下的曲线画成准确率 vs 端到端墙钟。

跨判决口径的点全部画出，并在图例里标 not_matched。
本图是位置关系，不是混口径排名。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CE = ROOT / "runs" / "publication_v24" / "compare_efficiency"
KIND_COLOR = {
    "unique_max_argmax": "#1f77b4",
    "strict_ttfs": "#ff7f0e",
    "rate": "#2ca02c",
    "official_latency_csnn": "#d62728",
}
KIND_LABEL = {
    "unique_max_argmax": "unique-max argmax",
    "strict_ttfs": "strict TTFS",
    "rate": "rate coding",
    "official_latency_csnn": "official latency + CSNN",
}


def load_curves(ce: Path) -> list:
    rows = []
    curve_dir = ce / "curves"
    if not curve_dir.exists():
        return rows
    for p in sorted(curve_dir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        rows.append(data)
    return rows


def load_summaries(ce: Path) -> list:
    recs = []
    for p in ce.glob("**/*.json"):
        if p.parent.name == "checks" or p.name in ("skip_log.json",) or "curves" in p.parts:
            continue
        if p.name.startswith("seed_"):
            recs.append(json.loads(p.read_text(encoding="utf-8")))
    return recs


def write_csv(recs: list, dest: Path) -> None:
    fields = [
        "protocol", "method", "dataset", "seed", "metric_kind", "not_matched",
        "architecture", "n_params", "time_steps",
        "selected_val_acc", "selected_test_acc",
        "feature_seconds", "train_seconds", "end_to_end_seconds",
        "epochs_to_best_val", "seconds_to_best_val", "peak_memory_bytes",
    ]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow({k: r.get(k) for k in fields})


def _style(c: dict) -> tuple:
    proto = c.get("protocol", "")
    kind = c.get("metric_kind", "?")
    color = KIND_COLOR.get(kind, "#7f7f7f")
    ls = {"P1": "-", "P2": "--", "smoke": ":"}.get(proto, "-")
    return color, ls, kind


def plot(curves: list, recs: list, dest: Path, title: str) -> None:
    datasets = []
    for c in curves:
        ds = c.get("dataset", "?")
        if ds not in datasets:
            datasets.append(ds)
    if not datasets:
        datasets = ["mnist"]
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 5.6), sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    kind_handles = {}
    for ax, ds in zip(axes, datasets):
        for c in curves:
            if c.get("dataset") != ds:
                continue
            pts = c.get("points") or []
            if not pts:
                continue
            color, ls, kind = _style(c)
            xs = [max(float(p["seconds"]), 1e-3) for p in pts]
            ys = [p["val_acc"] for p in pts]
            line, = ax.plot(xs, ys, color=color, linestyle=ls, marker="o",
                            linewidth=1.3, markersize=3.2, alpha=0.9)
            if kind not in kind_handles:
                kind_handles[kind] = line
            last = pts[-1]
            ax.annotate(
                f"{c.get('protocol')} {c['method']}",
                (max(float(last["seconds"]), 1e-3), last["val_acc"]),
                textcoords="offset points", xytext=(4, 2), fontsize=6.5, color=color,
            )
        ax.axvline(3600.0, color="#444444", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("end-to-end wall-clock (s), log scale, same device")
        ax.set_title(ds)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("validation accuracy")
    kind_labels = [KIND_LABEL.get(k, k) for k in kind_handles]
    extra = [
        plt.Line2D([0], [0], color="k", linestyle="-", label="equal-epoch P1"),
        plt.Line2D([0], [0], color="k", linestyle="--", label="nominal 60 min P2"),
        plt.Line2D([0], [0], color="#444444", linestyle=":", label="3600 s mark"),
    ]
    fig.legend(list(kind_handles.values()) + extra, kind_labels + [h.get_label() for h in extra],
               fontsize=7, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, fontsize=11)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(dest, dpi=140)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ce_root", default=str(CE))
    p.add_argument("--title", default=None)
    args = p.parse_args(argv)
    ce = Path(args.ce_root)
    curves = load_curves(ce)
    recs = load_summaries(ce)
    protocols = sorted({c.get("protocol") for c in curves})
    smoke_only = protocols == ["smoke"] or protocols == []
    if not smoke_only:
        curves = [c for c in curves if c.get("protocol") != "smoke"]
        recs_csv = [r for r in recs if r.get("protocol") != "smoke"]
    else:
        recs_csv = recs
    title = args.title or (
        "Phase 0 smoke (2 epochs × 200 samples) — not a ranking"
        if smoke_only else
        "Accuracy vs end-to-end wall-clock (same device; mixed metrics marked not_matched)"
    )
    write_csv(recs, ce / "summary.csv")
    write_csv(recs_csv, ce / "summary_p1p2.csv")
    plot(curves, recs_csv, ce / "accuracy_vs_time.png", title)
    print(f"curves={len(curves)} runs={len(recs)} p1p2={len(recs_csv)} -> {ce / 'accuracy_vs_time.png'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
