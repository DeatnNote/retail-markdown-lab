"""Figure for the README: season margin change by policy (mean and range across retailers)."""
import glob
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")
BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.titlelocation": "left"})
ROWS = [("2_newsvendor_buy", "Newsvendor buy"), ("3_plus_pack_allocation", "+ pack & allocation MILP"),
        ("4_plus_markdown_opt", "+ optimized markdowns (full)"), ("4_oracle_markdown", "Full, true demand (upper bound)"),
        ("markdown_only_on_current", "Markdowns only, current buy"), ("4_ignore_censoring_elast", "Full, stock-outs ignored"),
        ("4_naive_elasticity", "Full, naive elasticities")]


def main():
    R = [json.load(open(p)) for p in glob.glob("results/seed_*.json")]
    base = np.array([r["policies"]["1_current_practice"]["margin"] for r in R])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for y, (k, lab) in enumerate(ROWS):
        v = (np.array([r["policies"][k]["margin"] for r in R]) / base - 1) * 100
        col = ORANGE if "naive" in k or "ignored" in lab else BLUE
        ax.barh(y, v.mean(), color=col, height=0.6)
        ax.plot([v.min(), v.max()], [y, y], color=INK, lw=1.2)
        ax.text(max(v.max(), v.mean()) + 0.4, y, f"{v.mean():+.1f}%", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(ROWS)), [r[1] for r in ROWS])
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel(f"Season margin vs. current practice (%); bar = mean, line = range over {len(R)} retailers")
    ax.set_title("Where the margin comes from", color=INK)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig("results/figures/margin_by_policy.png", dpi=150)
    print("figure written")


if __name__ == "__main__":
    main()
