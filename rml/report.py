"""results/seed_*.json -> RESULTS.md (mean ± sd over seeds).   python -m rml.report"""
import glob
import json

import numpy as np
import pandas as pd

R = [json.load(open(p)) for p in sorted(glob.glob("results/seed_*.json"), key=lambda p: int(p.split("_")[-1][:-5]))]
NAMES = {
    "1_current_practice": "Current practice: buy 1.1x forecast, standard packs by traffic, 30%/50% markdowns at weeks 8/11",
    "2_newsvendor_buy": "+ newsvendor buy depth",
    "3_plus_pack_allocation": "+ prepack & allocation MILP",
    "4_plus_markdown_opt": "+ optimized markdowns (full system)",
}
ABL = {
    "markdown_only_on_current": "Optimized markdowns only (current buy & allocation)",
    "4_no_inseason_reforecast": "Full system, markdowns without in-season re-forecast",
    "4_ignore_censoring_elast": "Full system, elasticities that ignore stock-outs",
    "4_naive_elasticity": "Full system, naive regression elasticities",
    "4_oracle_markdown": "Full system, markdowns with TRUE demand parameters (upper bound)",
}


def ms(v, fmt="{:.1%}"):
    v = np.asarray(v, float)
    return f"{fmt.format(v.mean())} ± {fmt.format(v.std(ddof=1))}"


def main():
    n = len(R)
    L = ["# Results\n",
         f"{n} independent simulated retailers (100 styles, 30 stores, 5 sizes, 14-week season). For each one, demand is "
         "estimated from two history seasons, the new season is planned, and every policy is played out against the TRUE "
         "demand with identical random draws. Mean ± sd across retailers. All data simulated.\n"]

    L += ["## 1. Estimating demand from censored history\n",
          "| Estimator | Elasticity MAE | Bias |", "|---|---:|---:|"]
    for k, lab in (("elasticity_naive", "Naive: log sales on log price per item"),
                   ("elasticity_ignore_censoring", "Poisson model with seasonality, stock-outs ignored"),
                   ("elasticity", "Poisson model with seasonality and censoring"),
                   ("elasticity_shrunk", "... + empirical-Bayes shrinkage to category")):
        L.append(f"| {lab} | {ms([r['estimation'][k]['mae'] for r in R], '{:.3f}')} | {ms([r['estimation'][k]['bias'] for r in R], '{:+.3f}')} |")
    L.append(f"\nTrue elasticities range about -3.5 to -0.3 (category means -1.1 to -2.0). Size-curve error (mean absolute error in size share): "
             f"{ms([r['estimation']['offsets_naive']['size_share_mae'] for r in R], '{:.4f}')} from early-week sales vs "
             f"{ms([r['estimation']['offsets']['size_share_mae'] for r in R], '{:.4f}')} inside the censored model. "
             f"Largest error in the estimated seasonal index: {ms([r['estimation']['season_curve_max_abs_error'] for r in R], '{:.3f}')}.\n")
    L.append("The naive regression gets the SIGN wrong: markdowns happen late in the season when demand is already falling, so "
             "lower prices line up with lower sales. Ignoring stock-outs makes items look less price-sensitive, because the extra "
             "demand a discount creates is capped by inventory. Shrinkage helps only slightly here because two seasons of weekly "
             "store data already pin most items down.\n")

    base = np.array([r["policies"]["1_current_practice"]["margin"] for r in R])
    L += ["## 2. Season gross margin by policy (vs. current practice)\n",
          "| Policy | Margin change | Retailers improved | Sell-through | Leftover units (share of buy) | Avg discount on units sold |",
          "|---|---:|---:|---:|---:|---:|"]
    for k, lab in list(NAMES.items()) + list(ABL.items()):
        m = np.array([r["policies"][k]["margin"] for r in R])
        st = [r["policies"][k]["sell_through"] for r in R]
        lo = [r["policies"][k]["leftover_units"] / r["policies"][k]["units_bought"] for r in R]
        dc = [r["policies"][k]["avg_discount_on_units_sold"] for r in R]
        chg = "—" if k == "1_current_practice" else ms(m / base - 1, "{:+.1%}")
        imp = "—" if k == "1_current_practice" else f"{(m > base).sum()}/{n}"
        L.append(f"| {lab} | {chg} | {imp} | {ms(st)} | {ms(lo)} | {ms(dc)} |")
        if k == "4_plus_markdown_opt":
            L.append("| *Ablations* | | | | | |")
    full = np.array([r["policies"]["4_plus_markdown_opt"]["margin"] for r in R])
    alloc = np.array([r["policies"]["3_plus_pack_allocation"]["margin"] for r in R])
    buy = np.array([r["policies"]["2_newsvendor_buy"]["margin"] for r in R])
    orc = np.array([r["policies"]["4_oracle_markdown"]["margin"] for r in R])
    L.append(f"\nStep by step: newsvendor buy {ms(buy / base - 1, '{:+.1%}')}; pack MILP on top {ms(alloc / buy - 1, '{:+.1%}')}; "
             f"optimized markdowns on top {ms(full / alloc - 1, '{:+.1%}')}. The estimated-model markdowns capture "
             f"{ms((full - alloc) / (orc - alloc), '{:.0%}')} of the gain available with perfect knowledge of demand.\n")

    rows = []
    for r in R:
        rows += r["markdown_by_sensitivity"]
    t = pd.DataFrame(rows).groupby("tercile").agg(first=("first_markdown_week", "mean"), gain=("margin_gain", "mean"))
    L += ["## 3. What the markdown optimizer does differently\n",
          "| Items | First markdown week (optimized; rule = week 8) | Margin gain vs rule, per retailer |", "|---|---:|---:|"]
    for k in ("most price-sensitive", "middle", "least price-sensitive"):
        if k in t.index:
            L.append(f"| {k} | {t.loc[k, 'first']:.1f} | ${t.loc[k, 'gain']:,.0f} |")
    packs = pd.concat([pd.Series(r["pack_choices"]) for r in R]).groupby(level=0).sum().sort_values(ascending=False)
    L.append("\nThe optimizer starts markdowns EARLY on the least price-sensitive items (likely because a late discount barely moves them, so "
             "excess stock has to be worked down over more weeks) and holds the most price-sensitive items at full price "
             "much longer (week 15 = never marked down), likely because a short, late discount is enough to clear them. "
             "A single 30%/50% calendar treats both groups the same.\n")
    L.append("Prepack configurations chosen by the allocation MILP (items x retailers): " +
             ", ".join(f"{k} ({v})" for k, v in packs.items()) + ". Despite stock-out rates that differ by size and region in "
             "the history, smarter packs added only about 0.1% margin once the buy itself was right-sized: most of the value is "
             "in how much to buy and when to mark down.\n")

    P = pd.DataFrame([p for r in R for p in r["pilots"]])
    L += ["## 4. Measuring the markdown policy with a store pilot\n",
          f"{len(P)} randomized pilots ({len(P) // n} per retailer): 15 of 30 stores get optimized markdowns, 15 keep the rule. "
          "Outcome: store season margin. Truth: the same treated stores under the rule, with identical random draws.\n",
          "| | Diff. in means | CUPED (last season's store margin) |", "|---|---:|---:|",
          f"| Mean estimate per store | ${P.diff_in_means.mean():,.0f} | ${P.cuped.mean():,.0f} |",
          f"| Mean true effect per store | ${P.true_effect_per_store.mean():,.0f} | ${P.true_effect_per_store.mean():,.0f} |",
          f"| Mean standard error | ${P.se.mean():,.0f} | ${P.se_cuped.mean():,.0f} |",
          f"| 95% CI covers truth | {P.covers.mean():.0%} | {P.covers_cuped.mean():.0%} |",
          f"| Significant at 5% (power) | {P.significant.mean():.0%} | {P.significant_cuped.mean():.0%} |",
          f"\nCUPED cut the standard error by {1 - P.se_cuped.mean() / P.se.mean():.0%}: store traffic explains most of the "
          "variation in store margin, so last season's margin is a strong covariate. Without it, a 30-store pilot would "
          "almost never detect a real 4-5% margin gain. Coverage is a little under 95% with only 15 stores per arm; "
          "t-based intervals (df ~ 28) would widen them by about 5%.\n"]
    with open("RESULTS.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
