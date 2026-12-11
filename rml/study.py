"""
Monte Carlo study over independent simulated retailers (seeds). For each seed:
  1. simulate two history seasons under current practice and estimate demand from them;
  2. plan the new season under several policy combinations and play each one out against the
     TRUE demand with identical random draws (common random numbers);
  3. run randomized store pilots of the markdown policy and compare the measured lift with truth.

  python -m rml.study            (results/seed_<k>.json; resumable)
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

from . import policies as P
from .estimate import fit_all
from .sim import N_STORES, history, make_world, planning_forecast

warnings.filterwarnings("ignore")
SEEDS = list(range(10))
PILOTS_PER_SEED = 10
OUT = "results"


def summarize(o):
    return {"margin": float(o.margin.sum()), "revenue": float(o.revenue.sum()), "cost": float(o.cost.sum()),
            "salvage": float(o.salvage.sum()), "units_bought": int(o.bought.sum()), "units_sold": int(o.units_sold.sum()),
            "sell_through": float(o.units_sold.sum() / o.bought.sum()), "leftover_units": int(o.leftover.sum())}


def avg_discount(S):
    w = S.sales.sum((1, 2))                                              # items x stores? -> items x weeks below
    sold = S.sales.sum((1, 2))                                           # items x weeks
    disc = 1 - S.price_ratio.mean(1)                                     # items x weeks
    del w
    return float((sold * disc).sum() / sold.sum())


def history_store_margin(h):
    from .sim import COST_RATE, SALVAGE_RATE
    d = h[h.season == -1]
    rev = (d.units_sold * d.price).groupby(d.store_id).sum()
    start = d[d.week == 0].groupby("store_id").apply(lambda x: (x.begin_inventory * x.full_price).sum())
    last = d[d.week == d.week.max()]
    left = last.groupby("store_id").apply(lambda x: ((x.begin_inventory - x.units_sold) * x.full_price).sum())
    return (rev - COST_RATE * start + SALVAGE_RATE * left).reindex(range(N_STORES)).to_numpy()


def run_seed(seed):
    t0 = time.time()
    world = make_world(seed)
    h = history(world, planning_forecast(world))
    E = fit_all(h)
    it = world["items"]
    est = E["items"].merge(it[["item_id", "elasticity"]].rename(columns={"elasticity": "true"}), on="item_id")
    res = {"seed": seed, "estimation": {}}
    for c in ("elasticity_naive", "elasticity_ignore_censoring", "elasticity", "elasticity_shrunk"):
        err = est[c] - est.true
        res["estimation"][c] = {"mae": float(err.abs().mean()), "bias": float(err.mean())}
    true_off = world["stores"].traffic.to_numpy()[:, None] * world["size_share"]
    true_share = world["size_share"]
    for k in ("offsets_naive", "offsets"):
        o = E[k]
        res["estimation"][k] = {"size_share_mae": float(np.abs(o / o.sum(1, keepdims=True) - true_share).mean())}
    del true_off
    res["estimation"]["season_curve_max_abs_error"] = float(np.abs(E["curve"] - world["season"]).max())
    res["estimation"]["forecast_log_sd"] = E["forecast_log_sd"]

    M = P.estimated_model(E)
    models = {"shrunk": M, "ignore_censoring": P.estimated_model(E, "elasticity_ignore_censoring"),
              "naive": P.estimated_model(E, "elasticity_naive"), "oracle": P.oracle_model(world)}
    inv = {}
    inv["current"], _ = P.buy_and_allocate(world, M, "current", "proportional")
    inv["newsvendor"], _ = P.buy_and_allocate(world, M, "newsvendor", "proportional")
    inv["newsvendor_milp"], alloc_info = P.buy_and_allocate(world, M, "newsvendor", "milp")
    res["pack_choices"] = pd.Series([a["packs"] for a in alloc_info]).value_counts().to_dict()
    runs = {
        "1_current_practice":        ("current", "rule", None, True),
        "2_newsvendor_buy":          ("newsvendor", "rule", None, True),
        "3_plus_pack_allocation":    ("newsvendor_milp", "rule", None, True),
        "4_plus_markdown_opt":       ("newsvendor_milp", "optimized", "shrunk", True),
        "markdown_only_on_current":  ("current", "optimized", "shrunk", True),
        "4_no_inseason_reforecast":  ("newsvendor_milp", "optimized", "shrunk", False),
        "4_ignore_censoring_elast":  ("newsvendor_milp", "optimized", "ignore_censoring", True),
        "4_naive_elasticity":        ("newsvendor_milp", "optimized", "naive", True),
        "4_oracle_markdown":         ("newsvendor_milp", "optimized", "oracle", True),
    }
    res["policies"] = {}
    rule_by_item = None
    for name, (iv, md, mk, rf) in runs.items():
        S = P.run_season(world, inv[iv], md, seed, model=models.get(mk), reforecast=rf)
        o = S.outcome()
        res["policies"][name] = {**summarize(o), "avg_discount_on_units_sold": avg_discount(S)}
        if name == "3_plus_pack_allocation":
            rule_by_item = o.margin.to_numpy()
        if name == "4_plus_markdown_opt":
            opt_by_item = o.margin.to_numpy()
            disc_item = 1 - S.price_ratio.mean(1)                        # items x weeks
            first_md = np.array([np.argmax(d > 0) if (d > 0).any() else 14 for d in disc_item])
    terc = pd.qcut(it.elasticity, 3, labels=["least price-sensitive", "middle", "most price-sensitive"])
    res["markdown_by_sensitivity"] = pd.DataFrame({"tercile": terc, "first_markdown_week": first_md + 1,
                                                   "margin_gain": opt_by_item - rule_by_item}).groupby("tercile").agg(
        first_markdown_week=("first_markdown_week", "mean"), margin_gain=("margin_gain", "sum")).reset_index().to_dict(orient="records")

    # randomized store pilots of the markdown policy (inventory from policy 3)
    base_inv = inv["newsvendor_milp"]
    S_rule = P.run_season(world, base_inv, "rule", seed)
    m_rule = P.store_margin(world, S_rule)
    pre = history_store_margin(h)
    rng = np.random.default_rng(seed + 500)
    pilots = []
    for _ in range(PILOTS_PER_SEED):
        treated = np.zeros(N_STORES, bool)
        treated[rng.choice(N_STORES, N_STORES // 2, replace=False)] = True
        S = P.run_season(world, base_inv, "optimized", seed, model=M, treated=treated)
        m = P.store_margin(world, S)
        truth = float((m[treated] - m_rule[treated]).mean())            # effect on the treated stores (same draws)
        diff = m[treated].mean() - m[~treated].mean()
        se = np.sqrt(m[treated].var(ddof=1) / treated.sum() + m[~treated].var(ddof=1) / (~treated).sum())
        theta = np.cov(m, pre)[0, 1] / pre.var(ddof=1)
        adj = m - theta * (pre - pre.mean())
        diff_c = adj[treated].mean() - adj[~treated].mean()
        se_c = np.sqrt(adj[treated].var(ddof=1) / treated.sum() + adj[~treated].var(ddof=1) / (~treated).sum())
        pilots.append({"true_effect_per_store": truth, "diff_in_means": float(diff), "se": float(se),
                       "cuped": float(diff_c), "se_cuped": float(se_c),
                       "covers": bool(abs(diff - truth) <= 1.96 * se), "covers_cuped": bool(abs(diff_c - truth) <= 1.96 * se_c),
                       "significant": bool(abs(diff) > 1.96 * se), "significant_cuped": bool(abs(diff_c) > 1.96 * se_c)})
    res["pilots"] = pilots
    res["seconds"] = time.time() - t0
    return res


def main(seeds=SEEDS):
    os.makedirs(OUT, exist_ok=True)
    for s in seeds:
        path = f"{OUT}/seed_{s}.json"
        if os.path.exists(path):
            continue
        r = run_seed(s)
        with open(path, "w") as fh:
            json.dump(r, fh, indent=2, default=float)
        p = r["policies"]
        base = p["1_current_practice"]["margin"]
        print(f"seed {s}: " + ", ".join(f"{k.split('_', 1)[1] if k[0].isdigit() else k} {v['margin'] / base - 1:+.1%}"
                                         for k, v in p.items() if k != "1_current_practice") + f" ({r['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or SEEDS)
