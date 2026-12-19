"""Render paired LIBERO success differences at a single-column print width."""

import json
import math
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
# Names and colours also match the blue and violet in nomoswam-alignment.svg.
PANELS = {
    "no_align": ("Full − no semantic loss", "#195d94"),
    "zero_margin": ("Full − zero margin", "#64479b"),
}
INK, MUTED, GRID = "#162b40", "#445c75", "#dce5ed"
WIDTH, HEIGHT = 234, 194.4  # points
LEFT, RIGHT = 49, 191


def contrast_rows(d, seeds):
    data = [(f"Seed {s}", d["seeds"][str(s)]) for s in seeds] + [("Mean", d)]
    rows = []
    for label, stats in data:
        n = 6000 if label == "Mean" else 2000
        value = (stats["full_only"] - stats["control_only"]) * 100 / n
        if stats["n"] != n or not math.isclose(value, stats["gain_pp"], abs_tol=1e-6):
            raise ValueError(f"Incomplete or inconsistent paired counts for {label}")
        rows.append((label, value))
    return rows


def signed(x):
    return f"{x:+.2f}".replace("-", "−") if x else "0.00"


def graph(report):
    if report["plan"]["seeds"] != [42, 73, 137] or len(report["runs"]) != 9:
        raise ValueError("All nine runs are required")
    contrasts = report["full_minus_control"]
    rows = {k: contrast_rows(contrasts[k], report["plan"]["seeds"]) for k in PANELS}
    intervals = {k: contrasts[k]["crossed_ci_pp"] for k in PANELS}
    extent = max(abs(x) for k in rows for x in [*intervals[k], *(m for _, m in rows[k])])
    bound = max(1, math.ceil(extent + 0.10))
    tick = math.ceil(bound / 3)
    bound = math.ceil(bound / tick) * tick

    def pos(v):
        return LEFT + (RIGHT - LEFT) * (v + bound) / (2 * bound)

    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()
    for j, (key, (header, color)) in enumerate(PANELS.items()):
        top = 79 * j
        ax.text(4, top + 9, header, weight="bold", color=INK, va="center", size=9)
        ax.axhspan(top + 60, top + 74, color="#f1f5f9", lw=0)
        for v in range(-bound, bound + 1, tick):
            ax.plot(
                [pos(v)] * 2,
                [top + 18, top + 74],
                lw=0.85 if v == 0 else 0.5,
                color=MUTED if v == 0 else GRID,
            )
            if j == 1:
                ax.text(pos(v), 163, str(v).replace("-", "−"), ha="center", va="center", color=MUTED)
        for i, (label, value) in enumerate(rows[key]):
            y = top + 25 + i * 14
            mean = label == "Mean"
            font = {"weight": "bold" if mean else "normal", "va": "center", "color": INK}
            ax.text(4, y, label, **font)
            ax.text(WIDTH - 4, y, signed(value), ha="right", **font)
            if mean:
                lo, hi = map(pos, intervals[key])
                ax.plot([lo, hi], [y, y], color=color, lw=1.4, marker="|", ms=6, mew=1.1)
            ax.plot(
                pos(value),
                y,
                marker="D" if mean else "o",
                ms=5.0 if mean else 4.5,
                mfc=color if mean else "white",
                mec=color,
                mew=1.15,
                zorder=4,
            )
    ax.text(
        WIDTH / 2,
        182,
        "LIBERO success difference (percentage points)",
        ha="center",
        va="center",
        color=INK,
    )
    return fig


def main():
    report = json.loads((ROOT / "docs/data/libero_ablation.json").read_text())
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "libero-ablations",
        }
    )
    fig = graph(report)
    for fmt in ("pdf", "svg", "png"):
        fig.savefig(ROOT / f"docs/figures/libero-ablation.{fmt}", dpi=360, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
