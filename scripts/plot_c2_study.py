"""Generate publication-quality PDF, SVG, and PNG figures for the NomosWAM-C2 ICML study."""

import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#162b40", "#445c75", "#dce5ed"
BLUE, VIOLET, TEAL, AMBER, CORAL, SLATE = "#195d94", "#64479b", "#0f766e", "#b45309", "#b91c1c", "#64748b"


def setup_style():
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "nomoswam-c2",
        }
    )


def plot_results(report):
    conds = report["conditions"]
    contrasts = report["contrasts"]
    seeds = report["plan"]["seeds"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.19, wspace=0.45)

    # Panel A: 3-Seed Success Rates across Clean & 50% Uncurated Video Pools
    groups = [
        ("BC-10%\n(No Vid.)", "bc_10pct", SLATE),
        ("Gen-IDM", "clean_gen_idm", "#6b9ac4"),
        ("C2\n(Ours)", "clean_c2", BLUE),
        ("Gen-IDM", "uncur_gen_idm", "#d97706"),
        ("Contr. D", "uncur_dir_only", "#8b72be"),
        ("C2\n(Ours)", "uncur_c2", VIOLET),
    ]
    xs = np.array([0.0, 1.35, 2.35, 3.70, 4.70, 5.70])
    means = [conds[k]["mean"] * 100 for _, k, _ in groups]
    colors = [c for _, _, c in groups]

    # Subtle group background shading
    ax1.axvspan(0.85, 2.85, color="#eff6ff", alpha=0.75, zorder=0)
    ax1.axvspan(3.20, 6.20, color="#f5f3ff", alpha=0.75, zorder=0)

    ax1.bar(xs, means, width=0.72, color=colors, alpha=0.90, edgecolor=INK, linewidth=0.6, zorder=2)
    ax1.axhline(means[0], color=SLATE, ls="--", lw=0.85, alpha=0.75, zorder=1)
    for x, (_, key, _), m in zip(xs, groups, means):
        pts = [conds[key]["per_seed"][str(s)]["rate"] * 100 for s in seeds]
        jitter = np.array([-0.14, 0.0, 0.14])
        ax1.scatter(x + jitter, pts, s=20, facecolors="white", edgecolors=INK, linewidths=0.9, zorder=4)
        ax1.text(x, max(pts) + 1.4, f"{m:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=INK)

    ax1.text(1.85, 79.5, "Clean Videos (0%)", ha="center", va="top", fontsize=6.8, color=BLUE, fontweight="bold")
    ax1.text(4.70, 79.5, "Uncurated Videos (50%)", ha="center", va="top", fontsize=6.8, color=VIOLET, fontweight="bold")

    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for lbl, _, _ in groups], fontsize=6.6, color=INK)
    ax1.set_ylim(30, 82)
    ax1.set_ylabel("LIBERO-10% Success Rate (%)", color=INK, fontweight="bold")
    ax1.set_title("A. 3-Seed Paired Success (1,000 Official Trials / Model)", fontsize=8.3, fontweight="bold", color=INK, pad=8)
    ax1.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Paired Gain Forest Plot
    rows = [
        ("Clean: C2 − BC-10%", "clean_c2_minus_bc_10pct", BLUE),
        ("Clean: C2 − Gen-IDM", "clean_c2_minus_clean_gen_idm", TEAL),
        ("Uncur.: C2 − Gen-IDM", "uncur_c2_minus_uncur_gen_idm", VIOLET),
        ("Uncur.: C2 − BC-10%", "uncur_c2_minus_bc_10pct", "#7c3aed"),
        ("Uncur.: C2 − Dir-Only", "uncur_c2_minus_uncur_dir_only", AMBER),
    ]
    ys = np.arange(len(rows))[::-1]
    ax2.axvline(0, color=MUTED, lw=0.9, ls="-", zorder=1)
    for y, (lbl, ckey, col) in zip(ys, rows):
        c = contrasts[ckey]
        mean_g = c["gain_pp"]
        t_lo, t_hi = c["task_ci_pp"]
        x_lo, x_hi = c["crossed_ci_pp"]
        seed_vals = [c["seeds"][str(s)]["gain_pp"] for s in seeds]
        ax2.plot([x_lo, x_hi], [y, y], color=col, lw=1.1, alpha=0.45, zorder=2)
        ax2.plot([t_lo, t_hi], [y, y], color=col, lw=2.4, zorder=3)
        ax2.scatter(seed_vals, [y + 0.17, y, y - 0.17], s=18, facecolors="white", edgecolors=col, linewidths=0.9, zorder=4)
        ax2.scatter([mean_g], [y], marker="D", s=34, color=col, edgecolors=INK, linewidths=0.6, zorder=5)
        ax2.text(max(x_hi, max(seed_vals)) + 0.8, y, f"{mean_g:+.2f}", va="center", ha="left", fontsize=7.2, fontweight="bold", color=INK)

    ax2.set_yticks(ys)
    ax2.set_yticklabels([lbl for lbl, _, _ in rows], fontsize=6.9, color=INK)
    ax2.set_xlabel("Paired Gain (percentage points)", color=INK, fontweight="bold")
    ax2.set_title("B. Paired Gains (Task CI & Task×Seed CI)", fontsize=8.3, fontweight="bold", color=INK, pad=8)
    ax2.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    xmin, xmax = ax2.get_xlim()
    ax2.set_xlim(min(-3.5, xmin - 0.8), xmax + 5.2)

    for fmt in ("pdf", "svg", "png"):
        fig.savefig(ROOT / f"docs/figures/nomoswam-c2-results.{fmt}", dpi=360, facecolor="white")
    plt.close(fig)


def plot_pathologies(report):
    """3-panel mechanism figure illustrating the three pathologies and our solutions."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.9, 2.75))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.83, bottom=0.22, wspace=0.36)

    # Panel A: Action Confounding
    labels_a = ["Expert\n$A^e$", "Hold\n$A_{\\mathrm{hold}}$", "Opposite\n$-u$"]
    vanilla_vals = [0.9595, 0.9041, 0.8069]
    c2_exp, c2_hold, c2_neg = [], [], []
    for cond in ("clean_c2", "uncur_c2"):
        for s_info in report["conditions"][cond]["diagnostics"].values():
            d = s_info.get("diag", {})
            if d:
                c2_exp.append(d["cos_v_exp"])
                c2_hold.append(d["cos_v_hold"])
                c2_neg.append(d["cos_v_neg_pose"])
    affine_vals = [float(np.mean(c2_exp)), float(np.mean(c2_hold)), float(np.mean(c2_neg))]

    x = np.arange(3)
    w = 0.34
    ax1.axhline(0, color=MUTED, lw=0.8)
    ax1.bar(x - w / 2, vanilla_vals, width=w, label="Vanilla MLP WAM", color=CORAL, alpha=0.84, edgecolor=INK, lw=0.5)
    ax1.bar(x + w / 2, affine_vals, width=w, label="Control-Affine (Ours)", color=BLUE, alpha=0.92, edgecolor=INK, lw=0.5)
    for xi, v1, v2 in zip(x, vanilla_vals, affine_vals):
        ax1.text(xi - w / 2 - 0.03, v1 + 0.04, f"{v1:+.2f}", ha="center", va="bottom", fontsize=6.1, color=CORAL, fontweight="bold")
        va = "bottom" if v2 >= 0 else "top"
        dy = 0.04 if v2 >= 0 else -0.05
        ax1.text(xi + w / 2 + 0.03, v2 + dy, f"{v2:+.2f}", ha="center", va=va, fontsize=6.1, color=BLUE, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=6.9)
    ax1.set_ylim(-1.08, 1.22)
    ax1.set_ylabel("Visual Cosine vs True $\\Delta v$", fontsize=7.4, fontweight="bold", color=INK)
    ax1.set_title("A. Pathology 1: Action Confounding", fontsize=7.9, fontweight="bold", color=INK, pad=7)
    ax1.legend(frameon=False, fontsize=6.2, loc="lower left")
    ax1.grid(axis="y", color=GRID, lw=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Instruction Confounding
    labels_b = ["Clean vs\nWrong\n(cos)", "Clean vs\nWrong\n(posterior)", "Clean vs\nFailed\n(posterior)"]
    pos_only = [0.560, 0.879, 0.774]
    contr = [0.998, 1.000, 0.876]
    x2 = np.arange(3)
    ax2.axhline(0.5, color=MUTED, ls=":", lw=0.8)
    ax2.bar(x2 - w / 2, pos_only, width=w, label="Positive-Only $D_\\psi$", color=AMBER, alpha=0.82, edgecolor=INK, lw=0.5)
    ax2.bar(x2 + w / 2, contr, width=w, label="Contrastive $D_\\psi$ (Ours)", color=VIOLET, alpha=0.92, edgecolor=INK, lw=0.5)
    for xi, v1, v2 in zip(x2, pos_only, contr):
        ax2.text(xi - w / 2 - 0.03, v1 + 0.018, f"{v1:.3f}", ha="center", va="bottom", fontsize=6.0, color=AMBER, fontweight="bold")
        ax2.text(xi + w / 2 + 0.03, v2 + 0.018, f"{v2:.3f}", ha="center", va="bottom", fontsize=6.0, color=VIOLET, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_b, fontsize=6.6)
    ax2.set_ylim(0.35, 1.15)
    ax2.set_ylabel("Unseen Clip AUROC", fontsize=7.4, fontweight="bold", color=INK)
    ax2.set_title("B. Pathology 2: Shared-Motion $D_\\psi$", fontsize=7.9, fontweight="bold", color=INK, pad=7)
    ax2.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, fontsize=6.1, loc="lower right")
    ax2.grid(axis="y", color=GRID, lw=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Action Hacking vs Causal Verification (400-trial Screen 1/2/5 ladder)
    c_labels = ["Diff.\n(no TR)", "Diff.\n(+TR)", "Noisy\nBest-of-K", "BC-10%\n(Floor)", "C2\n(Clean)"]
    c_vals = [8.75, 37.75, 40.75, 59.75, 70.25]
    c_cols = [CORAL, "#dc6803", "#d97706", SLATE, BLUE]
    x3 = np.arange(len(c_labels))
    ax3.bar(x3, c_vals, width=0.60, color=c_cols, alpha=0.90, edgecolor=INK, lw=0.5)
    for xi, v in zip(x3, c_vals):
        ax3.text(xi, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=INK)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(c_labels, fontsize=6.4)
    ax3.set_ylim(0, 85)
    ax3.set_ylabel("Closed-Loop Success (%)", fontsize=7.4, fontweight="bold", color=INK)
    ax3.set_title("C. Pathology 3: Hacking vs Verify", fontsize=7.9, fontweight="bold", color=INK, pad=7)
    ax3.grid(axis="y", color=GRID, lw=0.5)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    for fmt in ("pdf", "svg", "png"):
        fig.savefig(ROOT / f"docs/figures/nomoswam-c2-pathologies.{fmt}", dpi=360, facecolor="white")
    plt.close(fig)


def main():
    setup_style()
    report = json.loads((ROOT / "docs/data/libero_c2_study.json").read_text())
    plot_results(report)
    plot_pathologies(report)
    print("Saved polished nomoswam-c2-results and nomoswam-c2-pathologies (pdf, svg, png)")


if __name__ == "__main__":
    main()
