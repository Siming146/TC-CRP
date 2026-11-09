"""Read-only analysis for the route-B experiments (E1-E6).

Reads the frozen per-cell artifacts written by ``run_route_b_confirmation`` and
the historical H1 artifacts, and emits CSV tables, a Markdown summary and two
figures. No training and no model evaluation happens here.

Usage (repository root, training environment):

    PYTHONPATH=snn_cuda python snn_tools_placeholder  # see below
    PYTHONPATH=snn_cuda python snn_cuda/tools/analyze_route_b.py --experiment all
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STAGE = "route_b_experiments_20260923"
RUNS = REPO / "snn_cuda/runs/budget_tracking_v1" / STAGE
DOCS = REPO / "docs/budget_tracking_v1" / STAGE
EQUAL_J = REPO / "snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922"
H1_CONFIRM = REPO / "snn_cuda/runs/publication_v22/h1_confirm"
EXPERIMENT_DIRS = {"e1": "e1_temperature_spectrum", "e2": "e2_cifar10",
                   "e3": "e3_tight_bound", "e4": "e4_new_seeds",
                   "e5": "e5_longer_budget"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fmean(values):
    return sum(values) / len(values) if values else float("nan")


def fsd(values):
    if len(values) < 2:
        return 0.0
    mean = fmean(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def write_csv(path, rows, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns), extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def load_summary(experiment):
    path = RUNS / EXPERIMENT_DIRS[experiment] / "summary.json"
    return read_json(path) if path.exists() else None


def reference_a_accuracy():
    """Frozen A test accuracy from the equal-J protocol, by dataset."""
    values = {}
    for dataset in ("mnist", "fmnist"):
        accs = []
        for seed in (101, 211, 307, 401, 503):
            test = read_json(EQUAL_J / "A" / dataset / ("seed_" + str(seed)) / "test.json")
            accs.append(100 * test["metrics"]["accuracy"])
        values[dataset] = (fmean(accs), fsd(accs), accs)
    return values


# ------------------------------------------------------------------ E1 and E5
def analyze_e1():
    summary = load_summary("e1")
    if summary is None:
        return {"status": "not_started"}
    ref = reference_a_accuracy()
    rows, table = [], []
    for dataset in ("mnist", "fmnist"):
        for tau in ("0.01", "0.1", "1", "10", "100"):
            accs = [100 * r["test_accuracy"] for r in summary["cells"]
                    if r["dataset"] == dataset and ("%g" % r["tau"]) == tau]
            if not accs:
                continue
            rows.append({"dataset": dataset, "tau": tau, "n_seed": len(accs),
                         "mean_test_pct": fmean(accs), "sd_test_pct": fsd(accs),
                         "min_test_pct": min(accs), "max_test_pct": max(accs)})
        mean_a, sd_a, _ = ref[dataset]
        rows.append({"dataset": dataset, "tau": "rank(A, historical)", "n_seed": 5,
                     "mean_test_pct": mean_a, "sd_test_pct": sd_a,
                     "min_test_pct": min(ref[dataset][2]), "max_test_pct": max(ref[dataset][2])})
    for dataset in ("mnist", "fmnist"):
        table.append("| %s | %s |" % (dataset, " | ".join(
            "%.2f" % r["mean_test_pct"] for r in rows
            if r["dataset"] == dataset and r["tau"] != "rank(A, historical)")))
    write_csv(RUNS / "analysis" / "e1_temperature_spectrum.csv", rows,
              ("dataset", "tau", "n_seed", "mean_test_pct", "sd_test_pct",
               "min_test_pct", "max_test_pct"))
    _figure_e1(rows, ref)
    return {"status": "ok", "rows": rows, "table": table,
            "reference_a": {k: {"mean_pct": v[0], "sd_pct": v[1]} for k, v in ref.items()}}


def _figure_e1(rows, ref):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), sharey=True)
    taus = [0.01, 0.1, 1.0, 10.0, 100.0]
    for axis, dataset in zip(axes, ("mnist", "fmnist")):
        means = [next(r["mean_test_pct"] for r in rows
                      if r["dataset"] == dataset and r["tau"] == "%g" % tau) for tau in taus]
        sds = [next(r["sd_test_pct"] for r in rows
                    if r["dataset"] == dataset and r["tau"] == "%g" % tau) for tau in taus]
        axis.errorbar(taus, means, yerr=sds, marker="o", color="#d62728",
                      linewidth=1.8, capsize=3, label="temperature selector")
        mean_a, sd_a, _ = ref[dataset]
        axis.axhline(mean_a, color="#1f4e9c", linewidth=1.6, linestyle="-",
                     label="ranked A (historical, same protocol)")
        axis.fill_between([min(taus), max(taus)], mean_a - sd_a, mean_a + sd_a,
                          color="#1f4e9c", alpha=0.12)
        axis.axhline(10.0, color="0.45", linewidth=1.0, linestyle="--", label="chance")
        axis.set_xscale("log")
        axis.set_title("MNIST" if dataset == "mnist" else "Fashion-MNIST", fontsize=10)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Test accuracy (%)", fontsize=9)
    axes[0].legend(fontsize=7, loc="center left")
    figure.suptitle("Coordinate-rule temperature: ranked (small $\\tau$) to uniform (large $\\tau$)",
                    fontsize=10)
    figure.tight_layout()
    out = RUNS / "figures" / "e1_temperature_spectrum.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    plt.close(figure)


def analyze_e5():
    summary = load_summary("e5")
    if summary is None:
        return {"status": "not_started"}
    rows = []
    for dataset in ("mnist", "fmnist"):
        for method in ("A", "CUM", "H2"):
            js = sorted({p["J"] for r in summary["cells"]
                         if r["dataset"] == dataset and r["method"] == method
                         for p in r["validation"]})
            for J in js:
                vals = [100 * p["accuracy"] for r in summary["cells"]
                        if r["dataset"] == dataset and r["method"] == method
                        for p in r["validation"] if p["J"] == J]
                rows.append({"dataset": dataset, "method": method, "J": J,
                             "n_seed": len(vals), "mean_val_pct": fmean(vals),
                             "sd_val_pct": fsd(vals),
                             "mean_samples_seen": fmean([p["samples_seen"] for r in summary["cells"]
                                                         if r["dataset"] == dataset and r["method"] == method
                                                         for p in r["validation"] if p["J"] == J])})
    write_csv(RUNS / "analysis" / "e5_longer_budget.csv", rows,
              ("dataset", "method", "J", "n_seed", "mean_val_pct", "sd_val_pct",
               "mean_samples_seen"))
    _figure_e5(rows)
    return {"status": "ok", "rows": rows}


def _figure_e5(rows):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt

    colors = {"A": "#1f77b4", "CUM": "#d62728", "H2": "#2ca02c"}
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), sharey=True)
    for axis, dataset in zip(axes, ("mnist", "fmnist")):
        for method in ("A", "CUM", "H2"):
            family = sorted([r for r in rows if r["dataset"] == dataset and r["method"] == method],
                            key=lambda r: r["J"])
            axis.errorbar([r["J"] / 1e6 for r in family], [r["mean_val_pct"] for r in family],
                          yerr=[r["sd_val_pct"] for r in family], marker="s",
                          color=colors[method], linewidth=1.8, capsize=3, label=method)
        axis.axvline(12.7488, color="0.6", linewidth=1.0, linestyle=":")
        axis.set_title("MNIST" if dataset == "mnist" else "Fashion-MNIST", fontsize=10)
        axis.grid(alpha=0.25)
    axes[0].set_xlabel("cumulative unit actions $J$ (millions)", fontsize=9)
    axes[0].set_ylabel("Validation accuracy (%)", fontsize=9)
    axes[0].legend(fontsize=8)
    figure.suptitle("Extended budget axis (dotted line = historical endpoint)", fontsize=10)
    figure.tight_layout()
    out = RUNS / "figures" / "e5_longer_budget.pdf"
    figure.savefig(out)
    plt.close(figure)


# ------------------------------------------------------------------------ E2
def analyze_e2():
    summary = load_summary("e2")
    if summary is None:
        return {"status": "not_started"}
    rows = []
    for method in ("A", "CUM", "H2", "RAND"):
        accs = [100 * r["test_accuracy"] for r in summary["cells"] if r["method"] == method]
        js = sorted({p["J"] for r in summary["cells"] if r["method"] == method
                     for p in r["validation"]})
        curve = []
        for J in js:
            vals = [100 * p["accuracy"] for r in summary["cells"] if r["method"] == method
                    for p in r["validation"] if p["J"] == J]
            curve.append("%.2f" % fmean(vals))
        rows.append({"dataset": "cifar10", "method": method, "n_seed": len(accs),
                     "mean_test_pct": fmean(accs), "sd_test_pct": fsd(accs),
                     "curve_means_pct": ";".join(curve)})
    write_csv(RUNS / "analysis" / "e2_cifar10.csv", rows,
              ("dataset", "method", "n_seed", "mean_test_pct", "sd_test_pct", "curve_means_pct"))
    return {"status": "ok", "rows": rows}


# ------------------------------------------------------------------------ E3
def analyze_e3():
    summary = load_summary("e3")
    if summary is None:
        return {"status": "not_started"}
    rows = []
    for dataset in ("mnist", "fmnist"):
        for bound in (16, 64, 256):
            for method in ("A", "CUM", "H2"):
                cells = [r for r in summary["cells"]
                         if r["dataset"] == dataset and r["bound"] == bound and r["method"] == method]
                if not cells:
                    continue
                reached = [r for r in cells if r["status"] == "complete"]
                drops, proposed = 0, 0
                for r in cells:
                    stats = r["weight_summary"]["stats"]
                    drops += stats["dropped_pairs"]
                    proposed += stats["proposed_pairs"]
                accs = [100 * r["test_accuracy"] for r in reached]
                rows.append({"dataset": dataset, "bound": bound, "method": method,
                             "n_cells": len(cells), "n_reached": len(reached),
                             "reach_rate": len(reached) / len(cells),
                             "drop_rate": (drops / proposed) if proposed else None,
                             "mean_test_pct_reached": fmean(accs) if accs else None,
                             "sd_test_pct_reached": fsd(accs) if accs else None,
                             "max_abs_W": max(r["weight_summary"]["max_abs_W"] for r in cells),
                             "coordinates_at_bound": max(r["weight_summary"]["coordinates_at_bound"]
                                                         for r in cells)})
    write_csv(RUNS / "analysis" / "e3_tight_bound.csv", rows,
              ("dataset", "bound", "method", "n_cells", "n_reached", "reach_rate",
               "drop_rate", "mean_test_pct_reached", "sd_test_pct_reached",
               "max_abs_W", "coordinates_at_bound"))
    return {"status": "ok", "rows": rows}


# ------------------------------------------------------------------------ E4
def analyze_e4():
    summary = load_summary("e4")
    if summary is None:
        return {"status": "not_started"}
    per_seed = {}
    for r in summary["cells"]:
        per_seed.setdefault((r["dataset"], r["seed"]), {})[r["method"]] = 100 * r["test_accuracy"]
    rows = []
    stats = {}
    for dataset in ("mnist", "fmnist"):
        contrasts = {"CUM-A": [], "H2-A": [], "H2-CUM": []}
        for (ds, seed), values in sorted(per_seed.items()):
            if ds != dataset or len(values) != 3:
                continue
            diffs = {"CUM-A": values["CUM"] - values["A"],
                     "H2-A": values["H2"] - values["A"],
                     "H2-CUM": values["H2"] - values["CUM"]}
            rows.append({"dataset": dataset, "seed": seed, "A": values["A"],
                         "CUM": values["CUM"], "H2": values["H2"],
                         "CUM-A_pp": diffs["CUM-A"], "H2-A_pp": diffs["H2-A"],
                         "H2-CUM_pp": diffs["H2-CUM"]})
            for key, value in diffs.items():
                contrasts[key].append(value)
        stats[dataset] = {}
        for key, values in contrasts.items():
            mean, sd = fmean(values), fsd(values)
            se = sd / math.sqrt(len(values)) if values else float("nan")
            stats[dataset][key] = {"n": len(values), "values": values, "mean": mean,
                                   "sample_sd": sd,
                                   "ci95": [mean - 2.776 * se, mean + 2.776 * se] if values else None,
                                   "positive": sum(1 for v in values if v > 0)}
    write_csv(RUNS / "analysis" / "e4_new_seeds.csv", rows,
              ("dataset", "seed", "A", "CUM", "H2", "CUM-A_pp", "H2-A_pp", "H2-CUM_pp"))
    return {"status": "ok", "rows": rows, "stats": stats}


# ------------------------------------------------------------------------ E6
def analyze_e6():
    summary = read_json(H1_CONFIRM / "summary.json")
    rows = []
    for run in summary["runs"]:
        rows.append({"dataset": run["dataset"], "seed": run["seed"],
                     "method": "H1", "val_pct": 100 * run["val"], "test_pct": 100 * run["test"],
                     "max_abs_W": run.get("max_abs_w"),
                     "final_update_l1": run.get("final_update_l1")})
    ref = reference_a_accuracy()
    for dataset in ("mnist", "fmnist"):
        for seed in (101, 211, 307, 401, 503):
            test = read_json(EQUAL_J / "A" / dataset / ("seed_" + str(seed)) / "test.json")
            result = read_json(EQUAL_J / "A" / dataset / ("seed_" + str(seed)) / "result.json")
            rows.append({"dataset": dataset, "seed": seed, "method": "A (fixed budget)",
                         "val_pct": 100 * result["metrics"][-1]["validation"]["accuracy"],
                         "test_pct": 100 * test["metrics"]["accuracy"],
                         "max_abs_W": None, "final_update_l1": None})
    write_csv(RUNS / "analysis" / "e6_h1_reference.csv", rows,
              ("dataset", "seed", "method", "val_pct", "test_pct", "max_abs_W", "final_update_l1"))
    grouped = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["method"]), []).append(row["test_pct"])
    summary_rows = [{"dataset": dataset, "method": method, "n_seed": len(values),
                     "mean_test_pct": fmean(values), "sd_test_pct": fsd(values)}
                    for (dataset, method), values in sorted(grouped.items())]
    write_csv(RUNS / "analysis" / "e6_h1_reference_summary.csv", summary_rows,
              ("dataset", "method", "n_seed", "mean_test_pct", "sd_test_pct"))
    return {"status": "ok", "rows": summary_rows}


ANALYZERS = {"e1": analyze_e1, "e2": analyze_e2, "e3": analyze_e3,
             "e4": analyze_e4, "e5": analyze_e5, "e6": analyze_e6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="all",
                        choices=tuple(ANALYZERS) + ("all",))
    args = parser.parse_args()
    targets = list(ANALYZERS) if args.experiment == "all" else [args.experiment]
    out = {}
    for name in targets:
        result = ANALYZERS[name]()
        out[name] = result
        print(json.dumps({"experiment": name, "status": result.get("status", "ok")},
                         ensure_ascii=False))
    path = RUNS / "analysis" / "route_b_analysis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
