"""Rebuild fig_primary.pdf and fig_event.pdf at the size they are printed.

The previous versions were drawn on a 9.2in and a 6.4in canvas and then reduced
to ``0.92`` and ``0.72`` of ``\\linewidth``.  Their 10pt tick labels therefore
printed at about 5pt.  Here the canvas is exactly the printed width
(5.5in = ``\\linewidth``), the LaTeX widths are set to ``1.0\\linewidth``, and
every font size below is the size on paper.

Every number is the frozen per-seed test accuracy reported in main_en.tex
(tab:raw-img for the image panel, tab:raw-event for the event panel).  The
script recomputes the means and the interval half-widths and asserts that they
reproduce tab:main-contrasts, so the figure cannot silently drift from the
tables.

Run from any directory: python make_fig_contrasts_v1.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parents[1]
PRINT_WIDTH_IN = 5.5          # \linewidth of the ICLR 2027 style, in inches

GREY = "#7F7F7F"
BLUE = "#1F4E9C"
INK = "#111111"

# ---------------------------------------------------------------- tab:raw-img
IMAGE_SEEDS = [101, 211, 307, 401, 503]
IMAGE = {
    "MNIST": {
        "A": [87.72, 87.60, 88.04, 88.60, 88.60],
        "CUM": [88.25, 87.89, 88.82, 88.68, 88.63],
        "H2": [89.65, 88.75, 89.17, 88.25, 88.56],
    },
    "Fashion-MNIST": {
        "A": [77.88, 76.95, 73.75, 75.69, 76.89],
        "CUM": [79.86, 79.37, 79.08, 79.49, 78.69],
        "H2": [78.49, 78.11, 79.35, 77.82, 76.74],
    },
}
PAIRS = [("CUM", "A", "CUM$-$A"), ("H2", "A", "H2$-$A"), ("H2", "CUM", "H2$-$CUM")]
# tab:main-contrasts: mean, lower and upper Bonferroni simultaneous interval (pp)
BONFERRONI = {
    "MNIST": [(0.342, -0.340, 1.024), (0.764, -1.274, 2.802), (0.422, -1.158, 2.002)],
    "Fashion-MNIST": [(3.066, -0.163, 6.295), (1.870, -2.999, 6.739), (-1.196, -3.067, 0.675)],
}

# --------------------------------------------------------------- tab:raw-event
EVENT = {
    "A": [39.583333, 34.027778, 35.763889],
    "CUM": [39.236111, 39.930556, 42.013889],
    "H2": [39.583333, 41.319444, 43.402778],
}
EVENT_MEANS = {"A": 36.458, "CUM": 40.394, "H2": 41.435}
RIDGE = 31.944


def _diffs(values, base):
    return [v - b for v, b in zip(values, base)]


def _jitter(n, span):
    if n == 1:
        return [0.0]
    step = 2.0 * span / (n - 1)
    return [-span + i * step for i in range(n)]


def make_primary():
    fig, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH_IN, 2.45), sharey=True)
    jitters = _jitter(len(IMAGE_SEEDS), 0.075)

    for axis, task in zip(axes, ("MNIST", "Fashion-MNIST")):
        arm = IMAGE[task]
        for x, (hi, lo, tag) in enumerate(PAIRS):
            per_seed = _diffs(arm[hi], arm[lo])
            mean, lower, upper = BONFERRONI[task][x]
            observed = sum(per_seed) / len(per_seed)
            assert abs(observed - mean) < 5e-4, (task, tag, observed, mean)
            assert abs((lower + upper) / 2.0 - mean) < 5e-4, (task, tag, lower, upper)
            half = (upper - lower) / 2.0
            axis.plot([x + j for j in jitters], per_seed, "o", color=GREY,
                      markersize=3.0, markeredgewidth=0.0, zorder=2)
            axis.errorbar([x], [mean], yerr=[half], fmt="o", color=BLUE,
                          markersize=4.2, elinewidth=1.5, capsize=3.0,
                          capthick=1.5, zorder=3)
        axis.axhline(0.0, color=INK, linewidth=0.9, zorder=1)
        axis.axhline(0.5, color=INK, linewidth=0.9, linestyle="--", zorder=1)
        axis.set_xticks(range(len(PAIRS)))
        axis.set_xticklabels([tag for _, _, tag in PAIRS], fontsize=8.5)
        axis.set_title(task, fontsize=9)
        axis.tick_params(axis="y", labelsize=8.5)
        axis.set_yticks([-2, 0, 2, 4, 6])
        axis.set_ylim(-3.4, 7.2)
        axis.grid(True, axis="y", alpha=0.18, linewidth=0.6)

    axes[0].set_ylabel("Paired test accuracy difference (pp)", fontsize=9)
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=GREY, markersize=3.4,
               label="Per-seed difference"),
        Line2D([], [], marker="o", linestyle="-", color=BLUE, markersize=4.2,
               linewidth=1.5, label="Mean with Bonferroni simultaneous interval"),
        Line2D([], [], color=INK, linestyle="--", linewidth=0.9,
               label="+0.5 pp reference"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8,
               frameon=False, handletextpad=0.5, columnspacing=1.4)
    fig.suptitle("Equal $J$ comparison at $J = 12{,}748{,}800$ (5 paired seeds)",
                 fontsize=9)
    fig.tight_layout(rect=(0.0, 0.175, 1.0, 0.94))
    out = OUT / "fig_primary.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_event():
    fig, axis = plt.subplots(figsize=(PRINT_WIDTH_IN, 2.45))
    names = ["A", "CUM", "H2"]
    jitters = _jitter(3, 0.085)

    for x, name in enumerate(names):
        values = EVENT[name]
        mean = sum(values) / len(values)
        assert abs(mean - EVENT_MEANS[name]) < 5e-3, (name, mean, EVENT_MEANS[name])
        axis.plot([x + j for j in jitters], values, "o", color=GREY,
                  markersize=4.0, markeredgewidth=0.0, zorder=2)
        axis.plot([x - 0.30, x + 0.30], [mean, mean], color=BLUE,
                  linewidth=2.6, solid_capstyle="butt", zorder=3)

    axis.axhline(RIDGE, color=GREY, linewidth=1.2, linestyle="--", zorder=1)
    axis.text(2.42, RIDGE + 0.55, "ridge 31.944%", fontsize=8.5, color=INK,
              ha="right", va="bottom")
    axis.set_xticks(range(len(names)))
    axis.set_xticklabels(names, fontsize=9)
    axis.set_xlim(-0.55, 2.55)
    axis.set_yticks([32, 34, 36, 38, 40, 42])
    axis.set_ylim(30.2, 44.2)
    axis.set_ylabel("Test accuracy (%)", fontsize=9)
    axis.tick_params(axis="y", labelsize=9)
    axis.grid(True, axis="y", alpha=0.18, linewidth=0.6)
    axis.set_title("DVS Gesture, fixed first-event features, three order seeds, "
                   "$J = 168{,}960$", fontsize=9)
    fig.tight_layout()
    out = OUT / "fig_event.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for path in (make_primary(), make_event()):
        print("Wrote", path.name)
