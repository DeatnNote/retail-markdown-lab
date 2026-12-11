"""  python -m rml.forecast_study  -> results/forecast.json   (~10-15 minutes)"""
import json
import time


from . import forecasting as FC
from .forecast_sim import make

LEVELS = ("style_store", "style_region", "style", "category")


def main(seed=0):
    t0 = time.time()
    d = make(seed)
    rows, cover, cost_rows = [], [], []
    for T in FC.ORIGINS:
        for h in FC.HORIZONS:
            tgt = T - 1 + h
            A = d["demand"][:, :, tgt].astype(float)
            A_sales = d["sales"][:, :, tgt].astype(float)
            preds = FC.simple_forecasts(d, T, h)
            preds["ets_top_down"] = FC.ets_top_down(d, T, h)
            lg = FC.lgbm_forecast(d, T, h, censor_aware=False, quantiles=(h == 4))
            preds["lgbm"] = lg["point"]
            preds["lgbm_censor_aware"] = FC.lgbm_forecast(d, T, h, censor_aware=True)["point"]
            for name, F in preds.items():
                r = {"origin": T, "horizon": h, "method": name}
                for lv in LEVELS:
                    r[f"wape_{lv}"] = FC.wape(FC.aggregate(F, d, lv), FC.aggregate(A, d, lv))
                    r[f"bias_{lv}"] = FC.bias(FC.aggregate(F, d, lv), FC.aggregate(A, d, lv))
                r["bias_vs_sales"] = FC.bias(F, A_sales)
                rows.append(r)
                if h == 1:
                    c, lost = FC.stocking_cost(F, 1.2, A)
                    cost_rows.append({"origin": T, "method": name, "cost": c, "lost_share": lost})
            if h == 1:
                c, lost = FC.stocking_cost(d["mu"][:, :, tgt], 1.2, A)
                cost_rows.append({"origin": T, "method": "true_mean_demand", "cost": c, "lost_share": lost})
            if h == 4:
                inside = (A >= lg["q10"]) & (A <= lg["q90"])
                cover.append({"origin": T, "coverage_80": float(inside.mean()),
                              "coverage_80_style_level_check": None})
            print(f"T={T} h={h} done {time.time() - t0:.0f}s", flush=True)
    json.dump({"rows": rows, "coverage": cover, "cost": cost_rows,
               "stockout_share": float(d["stockout"].mean())}, open("results/forecast.json", "w"), indent=2)
    print("done", round(time.time() - t0))


if __name__ == "__main__":
    main()
