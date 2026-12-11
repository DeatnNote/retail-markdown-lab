"""
Year-round ("core") footwear demand for forecasting: 120 styles x 30 stores in 3 regions, 182 weeks,
with KNOWN true demand.

  mean demand = base_item * store_size * annual_season[category](week) * trend_item ** t
                * promo effect (planned 25% off weeks, known in advance) * holiday bump (weeks 47-52)
  demand ~ Negative binomial around that mean; SALES = min(demand, stock), with occasional
  stock-outs, so sales understate demand in stock-out weeks.
About 20% of styles launch partway through the history (short series).
"""
import numpy as np
import pandas as pd

N_ITEMS, N_STORES, WEEKS = 120, 30, 182
REGIONS = ["east", "central", "west"]
CATEGORIES = ["running", "lifestyle", "trail", "kids"]


def make(seed=0):
    rng = np.random.default_rng(seed)
    cat = rng.choice(CATEGORIES, N_ITEMS, p=[0.35, 0.35, 0.15, 0.15])
    base = np.exp(rng.normal(np.log(2.0), 0.7, N_ITEMS))
    trend = np.exp(rng.normal(0, 0.003, N_ITEMS))
    launch = np.where(rng.random(N_ITEMS) < 0.2, rng.integers(40, 120, N_ITEMS), 0)
    elastic = rng.normal(-1.8, 0.4, N_ITEMS)
    region = rng.choice(REGIONS, N_STORES)
    size = np.exp(rng.normal(0, 0.45, N_STORES))
    w = np.arange(WEEKS)
    phase = {"running": 0.3, "lifestyle": 1.4, "trail": 2.6, "kids": 4.4}      # kids peak = back to school
    amp = {"running": 0.35, "lifestyle": 0.25, "trail": 0.55, "kids": 0.5}
    season = np.stack([np.exp(amp[c] * np.cos(2 * np.pi * (w / 52) - phase[c])) for c in cat])   # items x weeks
    holiday = np.where((w % 52 >= 46) & (w % 52 <= 51), 1.5, 1.0)
    promo = (rng.random((N_ITEMS, WEEKS)) < 0.08).astype(float)
    promo_mult = np.exp(elastic[:, None] * np.log(1 - 0.25 * promo))
    alive = w[None, :] >= launch[:, None]
    mu = (base[:, None, None] * size[None, :, None] * season[:, None, :] * trend[:, None, None] ** w
          * holiday[None, None, :] * promo_mult[:, None, :] * alive[:, None, :])
    k = 3.0
    demand = rng.negative_binomial(k, k / (k + np.maximum(mu, 1e-9)))
    stockout = rng.random(demand.shape) < 0.06
    stock = np.where(stockout, rng.integers(0, 2, demand.shape) * np.minimum(demand, 1), 10 ** 6)
    sales = np.minimum(demand, stock)
    return {"mu": mu, "demand": demand, "sales": sales, "stockout": stockout & (sales < demand), "promo": promo,
            "category": cat, "region": region, "launch": launch, "store_size": size, "seed": seed}


def long_table(d):
    i, s, t = np.meshgrid(np.arange(N_ITEMS), np.arange(N_STORES), np.arange(WEEKS), indexing="ij")
    return pd.DataFrame({"item": i.ravel(), "store": s.ravel(), "week": t.ravel(),
                         "sales": d["sales"].ravel(), "promo": np.repeat(d["promo"][:, None, :], N_STORES, 1).ravel(),
                         "stockout_flag": d["stockout"].ravel()})
