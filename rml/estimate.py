"""
Demand estimation from the history tables.

  offsets         store x size demand shares from the first two weeks (fresh inventory, full price)
  joint MLE       one Poisson likelihood for all items with item-season levels, a shared weekly
                  seasonal index and per-item elasticities. CENSORING: a store-size-week that sold
                  out only tells us demand was at least the inventory, so it enters as P(D >= inventory)
  shrinkage       empirical-Bayes pooling of item elasticities toward their category mean

Comparison estimators (to show what goes wrong): naive item-level regression of log sales on
log price (no seasonality control, censored weeks included) and the same MLE ignoring censoring.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.stats import poisson

from .sim import N_SIZES, N_STORES, SIZES, WEEKS


def prepare(h):
    h = h.copy()
    h["price_ratio"] = h.price / h.full_price
    h["censored"] = (h.units_sold >= h.begin_inventory) & (h.begin_inventory > 0)
    h["z"] = h["size"].map({s: i for i, s in enumerate(SIZES)})
    return h


def offsets(h):
    """Share of an item's demand by store x size, from weeks 0-1 at full price (pooled over items)."""
    e = h[(h.week <= 1) & (h.price_ratio > 0.99)]
    t = e.groupby(["store_id", "z"]).units_sold.sum().unstack().reindex(index=range(N_STORES), columns=range(N_SIZES)).fillna(0) + 0.5
    return (t / t.to_numpy().sum()).to_numpy()                         # stores x sizes, sums to 1


def joint_mle(h, off, use_censoring=True, ridge=1e-4):
    """
    One censored-Poisson likelihood for all items: item x season demand levels, a shared weekly
    seasonal index, store x size demand shares and one elasticity per item, estimated together
    (so seasonality, size curves and price effects are not confused, and sizes that sold out are
    not mistaken for unpopular ones). `off` only initialises the store x size shares.
    Analytic gradient; L-BFGS.
    """
    h = h[h.begin_inventory > 0]
    seasons = sorted(h.season.unique())
    n_items = int(h.item_id.max()) + 1
    S = len(seasons)
    lvl_idx = h.item_id.to_numpy() * S + h.season.map({s_: k for k, s_ in enumerate(seasons)}).to_numpy()
    wk = h.week.to_numpy()
    it = h.item_id.to_numpy()
    lp = np.log(h.price_ratio.to_numpy())
    sz = h.store_id.to_numpy() * N_SIZES + h.z.to_numpy()
    nO = N_STORES * N_SIZES
    y = h.units_sold.to_numpy().astype(float)
    inv = h.begin_inventory.to_numpy()
    cens = h.censored.to_numpy() if use_censoring else np.zeros(len(h), bool)
    nL, nW = n_items * S, WEEKS - 1
    ycens, invc = y[~cens], inv[cens]

    def unpack(th):
        a, wf = th[:nL], np.r_[0.0, th[nL:nL + nW]]
        e = th[nL + nW:nL + nW + n_items]
        g = th[nL + nW + n_items:]
        return a, wf, e, g

    def f(th):
        a, wf, e, g = unpack(th)
        eta = a[lvl_idx] + wf[wk] + e[it] * lp + g[sz]
        lam = np.exp(eta)
        g_eta = np.empty_like(lam)
        u = ~cens
        ll = (ycens * eta[u] - lam[u]).sum()
        g_eta[u] = ycens - lam[u]
        if cens.any():
            lc = lam[cens]
            lsf = poisson.logsf(invc - 1, lc)
            ll += lsf.sum()
            # d/d eta log P(D >= k) = lam * pmf(k-1) / sf(k-1)
            g_eta[cens] = lc * np.exp(poisson.logpmf(invc - 1, lc) - lsf)
        ga = np.bincount(lvl_idx, g_eta, nL)
        gw = np.bincount(wk, g_eta, WEEKS)[1:]
        ge = np.bincount(it, g_eta * lp, n_items)
        gg = np.bincount(sz, g_eta, nO)
        nll = -ll + ridge * (th ** 2).sum()
        return nll, -np.r_[ga, gw, ge, gg] + 2 * ridge * th

    g0 = np.log(off.ravel() * N_STORES)
    x0 = np.r_[np.full(nL, np.log(max(y.mean(), 0.05))), np.zeros(nW), np.full(n_items, -1.0), g0]
    r = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 5000})
    a, wf, e, g = unpack(r.x)
    # standard errors for elasticities: observed information, holding other parameters fixed
    eta = a[lvl_idx] + wf[wk] + e[it] * lp + g[sz]
    lam = np.exp(eta)
    info = np.bincount(it, lam * lp ** 2, n_items)
    se = 1 / np.sqrt(np.maximum(info, 1e-9))
    curve = np.exp(wf)
    curve = curve / curve.mean()
    cats = h.groupby("item_id").category.first().reindex(range(n_items))
    out = pd.DataFrame({"item_id": np.arange(n_items), "category": cats.to_numpy(), "elasticity": e, "se": se})
    shares = np.exp(g).reshape(N_STORES, N_SIZES)
    scale = shares.sum() / N_STORES                                     # so that offsets * N_STORES sum to N_STORES
    for k, s_ in enumerate(seasons):
        out[f"level_{s_}"] = a.reshape(n_items, S)[:, k] + np.log(np.exp(wf).mean()) + np.log(scale)
    return out, curve, shares / shares.sum(), bool(r.success)


def naive_elasticity(h):
    g = h.groupby(["item_id", "season", "week"]).agg(units=("units_sold", "sum"), pr=("price_ratio", "mean")).reset_index()
    out = []
    for i, d in g.groupby("item_id"):
        d = d[d.units > 0]
        X = sm.add_constant(np.c_[np.log(d.pr.to_numpy()), (d.season == d.season.max()).to_numpy(float)])
        out.append({"item_id": i, "elasticity": float(np.asarray(sm.OLS(np.log(d.units.to_numpy()), X).fit().params)[1])})
    return pd.DataFrame(out)


def shrink(est):
    """Empirical Bayes: shrink each item's elasticity toward its category mean by its precision."""
    out = est.copy()
    for c, d in est.groupby("category"):
        mu = np.average(d.elasticity, weights=1 / d.se ** 2)
        tau2 = max(np.var(d.elasticity, ddof=1) - np.mean(d.se ** 2), 0.01)
        w = tau2 / (tau2 + d.se ** 2)
        out.loc[d.index, "elasticity_shrunk"] = w * d.elasticity + (1 - w) * mu
        out.loc[d.index, "shrink_weight"] = w
    return out


def fit_all(history):
    h = prepare(history)
    off = offsets(h)
    off0 = off
    est, curve, off, ok = joint_mle(h, off0, use_censoring=True)
    est = shrink(est)
    unc = joint_mle(h, off0, use_censoring=False)[0][["item_id", "elasticity"]].rename(columns={"elasticity": "elasticity_ignore_censoring"})
    nav = naive_elasticity(h).rename(columns={"elasticity": "elasticity_naive"})
    est = est.merge(unc, on="item_id").merge(nav, on="item_id")
    lv = [c for c in est.columns if c.startswith("level_")]
    est["log_level_forecast"] = est[lv].mean(1)                     # next season's level: average of past seasons
    drift_var = max(np.var(est[lv[1]] - est[lv[0]], ddof=1) / 2, 0.0)
    return {"curve": curve, "offsets": off, "offsets_naive": off0, "items": est, "forecast_log_sd": float(np.sqrt(drift_var * 1.5)),
            "converged": ok}
