"""
Simulated apparel retailer with KNOWN demand parameters.

100 styles in 4 categories, 30 stores in 3 regions, 5 sizes, 14-week selling season. Weekly
demand for item i, store s, size z, week w at price p:

    mean = base_i * traffic_s * size_share[cat, region, z] * season[w] * (p / full_price_i) ** elasticity_i

Sales = min(Poisson(mean), on-hand inventory), so stock-outs CENSOR demand: sales are not demand.
Base demand drifts from season to season (forecast error), elasticities vary by item around a
category mean, and size curves differ by region (the south skews small, the north large).

Two history seasons are generated under "current practice": buy 1.1x forecast, ship a standard
1-2-2-2-1 prepack in proportion to store traffic, a couple of random 15%-off promo weeks, and
rule-based markdowns (30% off around week 8, 50% off around week 11). Because markdowns happen
when seasonal demand is already falling, a naive regression of sales on price is biased.
"""
import numpy as np
import pandas as pd

N_ITEMS, N_STORES, N_SIZES, WEEKS = 100, 30, 5, 14
SIZES = ["XS", "S", "M", "L", "XL"]
CATEGORIES = {"tops": -1.6, "bottoms": -1.3, "dresses": -2.0, "outerwear": -1.1}   # mean elasticity
ITEM_ELASTICITY_SD = 0.4
REGIONS = {"north": 0.8, "south": -0.8, "west": 0.0}                                # size-curve skew
BASE_SIZE_CURVE = np.array([0.08, 0.22, 0.32, 0.24, 0.14])
COST_RATE, SALVAGE_RATE = 0.45, 0.12       # unit cost and end-of-season jobber price, share of full price
MARKDOWN_LEVELS = np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.6])
STANDARD_PACK = np.array([1, 2, 2, 2, 1])
BASE_DRIFT_SD = 0.30                        # season-to-season change in an item's demand level


def season_curve(weeks=WEEKS):
    w = np.arange(1, weeks + 1)
    c = w ** 1.6 * np.exp(-w / 2.6)
    return c / c.mean()


def make_world(seed=0):
    rng = np.random.default_rng(seed)
    cats = rng.choice(list(CATEGORIES), N_ITEMS, p=[0.35, 0.25, 0.2, 0.2])
    items = pd.DataFrame({
        "item_id": np.arange(N_ITEMS), "category": cats,
        "full_price": rng.choice([29.99, 39.99, 49.99, 59.99, 79.99, 99.99], N_ITEMS),
        "elasticity": np.array([CATEGORIES[c] for c in cats]) + rng.normal(0, ITEM_ELASTICITY_SD, N_ITEMS),
        "base": np.exp(rng.normal(np.log(3.0), 0.6, N_ITEMS)),        # units / store-week at full price
    })
    items["elasticity"] = items.elasticity.clip(-3.5, -0.3)
    stores = pd.DataFrame({"store_id": np.arange(N_STORES),
                           "region": rng.choice(list(REGIONS), N_STORES),
                           "traffic": np.exp(rng.normal(0, 0.45, N_STORES))})
    stores["traffic"] /= stores.traffic.mean()
    # size share per store (region skew + small store noise)
    z = np.arange(N_SIZES) - 2
    skew = stores.region.map(REGIONS).to_numpy()[:, None] * 0.18 * z[None, :]
    share = BASE_SIZE_CURVE[None, :] * np.exp(skew + rng.normal(0, 0.05, (N_STORES, N_SIZES)))
    share /= share.sum(1, keepdims=True)
    drift = rng.normal(0, BASE_DRIFT_SD, (3, N_ITEMS))                # seasons -2, -1, 0
    return {"items": items, "stores": stores, "size_share": share, "season": season_curve(),
            "drift": drift, "seed": seed}


def mean_demand(world, season_idx, price_ratio):
    """price_ratio: (items, weeks) or (items, stores, weeks). Returns (items, stores, sizes, weeks)."""
    it, st = world["items"], world["stores"]
    base = it.base.to_numpy() * np.exp(world["drift"][season_idx])
    pr = price_ratio if price_ratio.ndim == 3 else np.broadcast_to(price_ratio[:, None, :], (N_ITEMS, N_STORES, WEEKS))
    m = (base[:, None, None, None] * st.traffic.to_numpy()[None, :, None, None]
         * world["size_share"][None, :, :, None] * world["season"][None, None, None, :]
         * (pr[:, :, None, :] ** it.elasticity.to_numpy()[:, None, None, None]))
    return m


def poisson_icdf(u, lam, kmax=200):
    k = np.zeros(lam.shape, np.int32)
    p = np.exp(-lam)
    F = p.copy()
    for i in range(1, kmax):
        more = u > F
        if not more.any():
            break
        k += more
        p = p * lam / i
        F = F + p
    return k


class Season:
    """Week-by-week simulation with common random numbers (same uniforms for every policy)."""

    def __init__(self, world, season_idx, inventory, seed):
        self.w, self.k = world, season_idx
        self.inv = inventory.astype(np.int64).copy()               # items x stores x sizes
        self.start_inv = self.inv.copy()
        self.u = np.random.default_rng(seed * 7919 + season_idx + 11).random((N_ITEMS, N_STORES, N_SIZES, WEEKS))
        self.sales = np.zeros((N_ITEMS, N_STORES, N_SIZES, WEEKS), np.int64)
        self.begin = np.zeros_like(self.sales)
        self.price_ratio = np.ones((N_ITEMS, N_STORES, WEEKS))
        self.week = 0
        it, st = world["items"], world["stores"]
        self._base = (it.base.to_numpy() * np.exp(world["drift"][season_idx]))[:, None, None] \
            * st.traffic.to_numpy()[None, :, None] * world["size_share"][None, :, :]
        self._eps = it.elasticity.to_numpy()

    def step(self, price_ratio_now):
        """price_ratio_now: (items,) or (items, stores) for the current week."""
        w = self.week
        pr = price_ratio_now if np.ndim(price_ratio_now) == 2 else np.broadcast_to(np.asarray(price_ratio_now)[:, None], (N_ITEMS, N_STORES))
        self.price_ratio[:, :, w] = pr
        lam = self._base * self.w["season"][w] * (pr[:, :, None] ** self._eps[:, None, None])
        d = poisson_icdf(self.u[..., w], lam)
        s = np.minimum(d, self.inv)
        self.begin[..., w] = self.inv
        self.sales[..., w] = s
        self.inv -= s
        self.week += 1

    def outcome(self):
        it = self.w["items"]
        fp = it.full_price.to_numpy()
        rev = (self.sales * (self.price_ratio[:, :, None, :] * fp[:, None, None, None])).sum((1, 2, 3))
        bought = self.start_inv.sum((1, 2))
        left = self.inv.sum((1, 2))
        cost = bought * fp * COST_RATE
        salvage = left * fp * SALVAGE_RATE
        units = self.sales.sum((1, 2, 3))
        return pd.DataFrame({"item_id": it.item_id, "bought": bought, "units_sold": units, "leftover": left,
                             "revenue": rev, "cost": cost, "salvage": salvage,
                             "margin": rev + salvage - cost, "sell_through": units / np.maximum(bought, 1)})


# ---------------------------------------------------------------- current practice (history and baseline)
def proportional_allocation(total_units, traffic, pack=STANDARD_PACK):
    """Whole standard packs to stores in proportion to traffic (largest remainder)."""
    packs = int(total_units // pack.sum())
    share = traffic / traffic.sum() * packs
    n = np.floor(share).astype(int)
    rem = packs - n.sum()
    n[np.argsort(-(share - n))[:rem]] += 1
    return n[:, None] * pack[None, :]                                 # stores x sizes


def rule_markdown_schedule(rng=None, jitter=False):
    """Current practice: 30% off from week 8, 50% off from week 11 (weeks 0-indexed 7 and 10)."""
    s = np.zeros(WEEKS)
    a, b = 7, 10
    if jitter:
        a += rng.integers(-1, 2)
        b += rng.integers(-1, 2)
    s[a:] = 0.3
    s[b:] = 0.5
    return s


def history(world, forecast_units):
    """Simulate seasons -2 and -1 under current practice. Returns a long store-size-week table."""
    rng = np.random.default_rng(world["seed"] + 1000)
    st = world["stores"]
    rows = []
    for k in (0, 1):
        inv = np.stack([proportional_allocation(1.1 * forecast_units[i], st.traffic.to_numpy()) for i in range(N_ITEMS)])
        S = Season(world, k, inv, world["seed"])
        md = np.stack([rule_markdown_schedule(rng, jitter=True) for _ in range(N_ITEMS)])
        promo = np.zeros((N_ITEMS, WEEKS))
        for i in range(N_ITEMS):
            wk = rng.choice(np.arange(1, 7), 2, replace=False)
            promo[i, wk] = 0.15
        disc = np.maximum(md, promo)
        for w in range(WEEKS):
            S.step(1 - disc[:, w])
        ii, ss, zz, ww = np.meshgrid(np.arange(N_ITEMS), np.arange(N_STORES), np.arange(N_SIZES), np.arange(WEEKS), indexing="ij")
        rows.append(pd.DataFrame({"season": k - 2, "item_id": ii.ravel(), "store_id": ss.ravel(), "size": np.array(SIZES)[zz.ravel()],
                                  "week": ww.ravel(), "price_ratio": np.repeat(S.price_ratio[:, :, None, :], N_SIZES, 2).ravel(),
                                  "begin_inventory": S.begin.ravel(), "units_sold": S.sales.ravel()}))
    h = pd.concat(rows, ignore_index=True)
    it = world["items"][["item_id", "category", "full_price"]]
    h = h.merge(it, on="item_id")
    h["price"] = (h.price_ratio * h.full_price).round(2)
    return h.drop(columns="price_ratio")


def planning_forecast(world):
    """The planner's season forecast used for history buys: true level with planning noise."""
    rng = np.random.default_rng(world["seed"] + 2000)
    it = world["items"]
    season_units = it.base.to_numpy() * N_STORES * world["season"].sum() * 0.8   # roughly accounts for markdown mix
    return season_units * np.exp(rng.normal(0, 0.25, N_ITEMS))
