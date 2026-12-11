"""
Weekly demand forecasting for year-round styles, backtested against TRUE demand.

Rolling origins (weeks 156, 162, 168, 174); horizons 1, 4 and 8 weeks ahead.
Methods
  naive               last observed week
  seasonal_naive      same week last year
  moving_avg_8        mean of the last 8 weeks
  ets_top_down        Holt-Winters (damped trend, 52-week seasonality, log scale) on each style's
                      TOTAL, split to stores by their recent share (cannot see promotions)
  lgbm                global LightGBM (Tweedie), one model per horizon: lags, rolling means, same
                      week last year, week of year, planned promotion, store/style attributes,
                      style age, recent stock-out share
  lgbm_censor_aware   same, but weeks that sold out are dropped as training TARGETS, so the
                      model learns demand rather than capped sales
Metrics at four levels (style x store, style x region, style, category): WAPE and bias vs. true
demand; 80% interval coverage from quantile LightGBM; and the cost of stocking to each forecast.
"""
import warnings

import numpy as np
import pandas as pd

from .forecast_sim import N_ITEMS, N_STORES

warnings.filterwarnings("ignore")
ORIGINS = (156, 162, 168, 174)
HORIZONS = (1, 4, 8)
MIN_T = 60


def _feats(d, T, h):
    """Feature matrix for every item-store, forecasting week T-1+h from data up to week T-1."""
    S = d["sales"].astype(float)
    tgt = T - 1 + h
    lag = lambda k: S[:, :, T - k]                                            # noqa: E731
    roll = lambda n: S[:, :, max(T - n, 0):T].mean(2)                         # noqa: E731
    same_ly = S[:, :, tgt - 52] if tgt - 52 >= 0 else np.full(S.shape[:2], np.nan)
    ly_roll = S[:, :, max(tgt - 54, 0):max(tgt - 49, 1)].mean(2) if tgt - 54 >= 0 else np.full(S.shape[:2], np.nan)
    age = np.maximum(T - d["launch"], 0)
    so = d["stockout"][:, :, max(T - 8, 0):T].mean(2)
    cat_code = pd.Categorical(d["category"]).codes
    reg_code = pd.Categorical(d["region"]).codes
    ii, ss = np.meshgrid(np.arange(N_ITEMS), np.arange(N_STORES), indexing="ij")
    F = pd.DataFrame({
        "lag1": lag(1).ravel(), "lag2": lag(2).ravel(), "lag3": lag(3).ravel(), "lag4": lag(4).ravel(),
        "roll4": roll(4).ravel(), "roll8": roll(8).ravel(), "roll26": roll(26).ravel(),
        "same_week_ly": same_ly.ravel(), "ly_window": ly_roll.ravel(),
        "item_total_roll8": np.repeat(S[:, :, max(T - 8, 0):T].sum(1).mean(1), N_STORES),
        "week_of_year": np.full(ii.size, tgt % 52), "promo_target": np.repeat(d["promo"][:, tgt], N_STORES),
        "promo_recent": np.repeat(d["promo"][:, max(T - 4, 0):T].mean(1), N_STORES),
        "category": np.repeat(cat_code, N_STORES), "region": np.tile(reg_code, N_ITEMS),
        "store_size_share": np.tile(S[:, :, :T].sum((0, 2)) / S[:, :, :T].sum(), N_ITEMS), "age": np.repeat(age, N_STORES),
        "stockout_share8": so.ravel(), "horizon": h,
    })
    return F


def _train_rows(d, T, h, censor_aware, step=2):
    X, y = [], []
    for t in range(MIN_T, T - h + 1, step):
        F = _feats(d, t, h)
        tgt = t - 1 + h
        yy = d["sales"][:, :, tgt].ravel().astype(float)
        keep = d["mu"][:, :, tgt].ravel() > 0                                 # style already launched
        if censor_aware:
            keep &= ~d["stockout"][:, :, tgt].ravel()
        X.append(F[keep])
        y.append(yy[keep])
    return pd.concat(X, ignore_index=True), np.concatenate(y)


def lgbm_forecast(d, T, h, censor_aware=False, quantiles=False, seed=0):
    import lightgbm as lgb
    X, y = _train_rows(d, T, h, censor_aware)
    params = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=2)
    m = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.3, **params).fit(X, y)
    Xt = _feats(d, T, h)
    out = {"point": np.maximum(m.predict(Xt), 0).reshape(N_ITEMS, N_STORES)}
    if quantiles:
        for q in (0.1, 0.9):
            mq = lgb.LGBMRegressor(objective="quantile", alpha=q, **params).fit(X, y)
            out[f"q{int(q * 100)}"] = np.maximum(mq.predict(Xt), 0).reshape(N_ITEMS, N_STORES)
    return out


def simple_forecasts(d, T, h):
    S = d["sales"].astype(float)
    tgt = T - 1 + h
    return {"naive": S[:, :, T - 1], "seasonal_naive": S[:, :, tgt - 52], "moving_avg_8": S[:, :, T - 8:T].mean(2)}


def ets_top_down(d, T, h):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    S = d["sales"].astype(float)
    out = np.zeros((N_ITEMS, N_STORES))
    share = S[:, :, T - 26:T].sum(2)
    share = share / np.maximum(share.sum(1, keepdims=True), 1e-9)
    for i in range(N_ITEMS):
        start = d["launch"][i]
        y = np.log1p(S[i, :, start:T].sum(0))
        try:
            if len(y) >= 2 * 52 + 4:
                f = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=52).fit()
            else:
                f = ExponentialSmoothing(y, trend="add", damped_trend=True).fit()
            tot = np.expm1(f.forecast(h)[-1])
        except Exception:
            tot = np.expm1(y[-8:].mean())
        out[i] = max(tot, 0) * share[i]
    return out


def aggregate(F, d, level):
    """item x store array -> array at a hierarchy level."""
    if level == "style_store":
        return F
    if level == "style_region":
        return np.stack([F[:, d["region"] == r].sum(1) for r in sorted(set(d["region"]))], 1)
    if level == "style":
        return F.sum(1)
    if level == "category":
        return np.array([F[d["category"] == c].sum() for c in sorted(set(d["category"]))])
    raise ValueError(level)


def wape(F, A):
    return float(np.abs(F - A).sum() / A.sum())


def bias(F, A):
    return float(F.sum() / A.sum() - 1)


def stocking_cost(F, sd_ratio, demand, margin=1.0, holding=0.25, z=1.28):
    """Stock each store-week to forecast + z * sd (a ~90% service target); cost = lost margin + holding."""
    stock = np.ceil(F + z * np.sqrt(np.maximum(F, 0.5)) * sd_ratio)
    lost = np.maximum(demand - stock, 0)
    left = np.maximum(stock - demand, 0)
    return float((margin * lost + holding * left).sum()), float(lost.sum() / demand.sum())
