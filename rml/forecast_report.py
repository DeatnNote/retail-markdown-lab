"""results/forecast.json -> FORECASTING.md.   python -m rml.forecast_report"""
import json

import numpy as np
import pandas as pd

from . import forecasting as FC
from .forecast_sim import make

R = json.load(open("results/forecast.json"))
NAMES = {"naive": "Naive (last week)", "seasonal_naive": "Seasonal naive (same week last year)",
         "moving_avg_8": "8-week moving average", "ets_top_down": "Holt-Winters on style totals, split to stores",
         "lgbm": "Global LightGBM", "lgbm_censor_aware": "Global LightGBM, stock-out weeks dropped as targets"}


def main():
    df = pd.DataFrame(R["rows"])
    g = df.groupby(["method", "horizon"]).mean(numeric_only=True)
    L = ["# Demand forecasting\n",
         "Simulated year-round footwear: 120 styles x 30 stores x 182 weeks, with promotions, holidays, launches and "
         f"stock-outs ({R['stockout_share']:.1%} of store-weeks sold out). Backtest: 4 rolling origins (weeks 156-174), "
         "horizons 1, 4 and 8 weeks. Errors are measured against TRUE demand, not capped sales. All data simulated.\n",
         "## Accuracy (WAPE, lower is better) by hierarchy level, 4 weeks ahead\n",
         "| Method | Style x store | Style x region | Style | Category | Bias (style x store) |", "|---|---:|---:|---:|---:|---:|"]
    for m, lab in NAMES.items():
        r = g.loc[(m, 4)]
        L.append(f"| {lab} | {r.wape_style_store:.1%} | {r.wape_style_region:.1%} | {r.wape_style:.1%} | "
                 f"{r.wape_category:.1%} | {r.bias_style_store:+.1%} |")
    d = make(0)
    floor = {lv: np.mean([FC.wape(FC.aggregate(d["mu"][:, :, T + 3], d, lv), FC.aggregate(d["demand"][:, :, T + 3].astype(float), d, lv))
                          for T in FC.ORIGINS]) for lv in ("style_store", "style_region", "style", "category")}
    L.append(f"| *Noise floor: the TRUE mean demand as the forecast* | {floor['style_store']:.1%} | {floor['style_region']:.1%} | "
             f"{floor['style']:.1%} | {floor['category']:.1%} | — |")
    L.append("\nAt style x store level, weekly demand averages under 3 units, so even a perfect forecast of the mean has a "
             "large WAPE; the useful comparison is the gap to that floor, and accuracy at the levels planners act on.\n")
    L += ["", "## Accuracy by horizon (style x region WAPE)\n", "| Method | 1 week | 4 weeks | 8 weeks |", "|---|---:|---:|---:|"]
    for m, lab in NAMES.items():
        L.append(f"| {lab} | " + " | ".join(f"{g.loc[(m, h)].wape_style_region:.1%}" for h in (1, 4, 8)) + " |")
    lc, la = g.loc[("lgbm", 4)], g.loc[("lgbm_censor_aware", 4)]
    L += ["", "## Stock-outs bias the forecast\n",
          f"Trained on raw sales, LightGBM under-forecast true demand by {lc.bias_style_store:+.1%} at 4 weeks "
          f"(against sales: {lc.bias_vs_sales:+.1%}). Dropping sold-out weeks as training targets moved demand bias to "
          f"{la.bias_style_store:+.1%}. Sold-out weeks record what was sold, not what customers wanted.\n"]
    cov = pd.DataFrame(R["coverage"]).coverage_80.mean()
    L.append(f"80% prediction intervals (quantile LightGBM, 4 weeks ahead, style x store) contained true demand "
             f"{cov:.0%} of the time.\n")
    c = pd.DataFrame(R["cost"]).groupby("method").mean(numeric_only=True)
    best = c.loc["true_mean_demand", "cost"]
    L += ["## What accuracy is worth: stocking each store-week to the forecast (1 week ahead)\n",
          "Stock = forecast + 1.28 x scaled Poisson s.d. (about a 90% service target). Cost = 1 per lost sale + 0.25 per "
          "unit left over. Benchmark: stocking to the true mean demand.\n",
          "| Method | Cost vs. true-mean benchmark | Share of demand lost |", "|---|---:|---:|"]
    for m, lab in list(NAMES.items()) + [("true_mean_demand", "True mean demand (benchmark)")]:
        L.append(f"| {lab} | {c.loc[m, 'cost'] / best - 1:+.0%} | {c.loc[m, 'lost_share']:.1%} |")
    open("FORECASTING.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
