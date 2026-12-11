"""Run a full season under a combination of buy, allocation and markdown policies (true demand)."""
import numpy as np
from scipy.stats import poisson

from . import optimize as O
from .sim import (MARKDOWN_LEVELS, N_ITEMS, N_SIZES, N_STORES, SALVAGE_RATE, WEEKS, Season,
                  rule_markdown_schedule)

RULE = rule_markdown_schedule()                                   # 30% from week 8, 50% from week 11
RULE_LEVEL = np.array([int(np.argmin(abs(MARKDOWN_LEVELS - d))) for d in RULE])


def estimated_model(est, elasticity_col="elasticity_shrunk"):
    it = est["items"].sort_values("item_id")
    return {"log_level": it.log_level_forecast.to_numpy(), "elasticity": it[elasticity_col].to_numpy(),
            "offsets": est["offsets"], "curve": est["curve"], "forecast_sd": est["forecast_log_sd"]}


def oracle_model(world, season_idx=2):
    it, st = world["items"], world["stores"]
    off = st.traffic.to_numpy()[:, None] * world["size_share"]
    return {"log_level": np.log(it.base.to_numpy()) + world["drift"][season_idx], "elasticity": it.elasticity.to_numpy(),
            "offsets": off / off.sum(), "curve": world["season"], "forecast_sd": 1e-3}


def buy_and_allocate(world, model, buy="newsvendor", alloc="milp"):
    it, st = world["items"], world["stores"]
    path = 1 - RULE
    inv = np.zeros((N_ITEMS, N_STORES, N_SIZES), int)
    info = []
    for i in range(N_ITEMS):
        fp = it.full_price.iloc[i]
        if buy == "newsvendor":
            q, _ = O.buy_quantity(model, i, fp, path)
        else:                                                          # current practice: 1.1 x expected demand
            q = int(1.1 * O.season_lambda(model, i, path).sum() * np.exp(model["forecast_sd"] ** 2 / 2))
        if alloc == "milp":
            units, used = O.allocate_packs(model, i, q, path, fp)
        else:
            units, used = O.proportional_standard(q, st.traffic.to_numpy()), ["standard_12221"]
        inv[i] = units
        info.append({"item_id": i, "buy": q, "shipped": int(units.sum()), "packs": "+".join(used)})
    return inv, info


def _expected_to_date(model, S, t0, stores):
    """Expected sales so far given actual prices and actual on-hand (E[min(D, on-hand)])."""
    lvl, eps = np.exp(model["log_level"]), model["elasticity"]
    off = model["offsets"][stores] * N_STORES
    pr = S.price_ratio[:, stores, :t0]                                  # items x g x t0
    lam = lvl[:, None, None, None] * off[None, :, :, None] * model["curve"][None, None, None, :t0] \
        * (pr[:, :, None, :] ** eps[:, None, None, None])
    b = S.begin[:, stores, :, :t0]
    bmax = int(b.max()) if b.size else 0
    if bmax == 0:
        return np.zeros(N_ITEMS)
    k = np.arange(bmax)
    sf = poisson.sf(k, lam[..., None])                                  # ... x bmax
    csum = np.concatenate([np.zeros(lam.shape + (1,)), np.cumsum(sf, -1)], -1)
    e = np.take_along_axis(csum, b[..., None], -1)[..., 0]
    return e.sum((1, 2, 3))


def markdown_decision(model, S, t0, stores, current_level, full_price, n0=8.0, reforecast=True):
    lvl, eps = np.exp(model["log_level"]), model["elasticity"]
    if reforecast:
        actual = S.sales[:, stores, :, :t0].sum((1, 2, 3))
        k = (actual + n0) / (_expected_to_date(model, S, t0, stores) + n0)
    else:
        k = np.ones(N_ITEMS)
    inv = S.inv[:, stores, :]
    in_stock_mass = (model["offsets"][stores][None] * (inv > 0)).sum((1, 2)) * N_STORES
    lv = 1 - MARKDOWN_LEVELS
    demand = (k * lvl * in_stock_mass)[:, None, None] * model["curve"][None, t0:, None] * (lv[None, None, :] ** eps[:, None, None])
    price = full_price[:, None] * lv[None, :]
    return O.markdown_exact(demand, price, inv.sum((1, 2)).astype(float), SALVAGE_RATE * full_price, current_level)


def run_season(world, inventory, markdown, seed, model=None, treated=None, reforecast=True):
    """
    markdown: "rule" or "optimized" (needs model). treated: boolean store mask for a pilot
    (treated stores optimized, others on the rule); None = all stores use `markdown`.
    """
    fp = world["items"].full_price.to_numpy()
    S = Season(world, 2, inventory, seed)
    groups = []
    if treated is None:
        groups = [(np.ones(N_STORES, bool), markdown)]
    else:
        groups = [(treated, "optimized"), (~treated, "rule")]
    level = {g: np.zeros(N_ITEMS, int) for g in range(len(groups))}
    plan = {g: None for g in range(len(groups))}
    for w in range(WEEKS):
        pr = np.ones((N_ITEMS, N_STORES))
        for g, (mask, pol) in enumerate(groups):
            if pol == "rule":
                level[g][:] = RULE_LEVEL[w]
            else:
                if w in O.CHECKPOINTS:
                    plan[g] = (w, markdown_decision(model, S, w, np.where(mask)[0], level[g], fp, reforecast=reforecast))
                if plan[g] is not None:
                    t0, path = plan[g]
                    level[g] = path[:, w - t0]
            pr[:, mask] = (1 - MARKDOWN_LEVELS[level[g]])[:, None]
        S.step(pr)
    return S


def store_margin(world, S):
    fp = world["items"].full_price.to_numpy()[:, None]
    from .sim import COST_RATE
    rev = (S.sales * (S.price_ratio[:, :, None, :] * fp[:, :, None, None])).sum((2, 3)).sum(0)
    cost = (S.start_inv.sum(2) * fp * COST_RATE).sum(0)
    salv = (S.inv.sum(2) * fp * SALVAGE_RATE).sum(0)
    return rev + salv - cost
