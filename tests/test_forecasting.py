import numpy as np

from rml import forecasting as FC
from rml.forecast_sim import N_ITEMS, N_STORES, make


def test_sales_never_exceed_demand_and_stockouts_cap_sales():
    d = make(3)
    assert (d["sales"] <= d["demand"]).all()
    assert (d["sales"][d["stockout"]] < d["demand"][d["stockout"]]).all()


def test_features_use_only_the_past():
    d = make(4)
    T, h = 120, 4
    F1 = FC._feats(d, T, h)
    d2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    d2["sales"][:, :, T:] = 999                                       # change the future
    F2 = FC._feats(d2, T, h)
    assert F1.drop(columns=[]).equals(F2)


def test_aggregation_preserves_totals():
    d = make(5)
    F = np.random.default_rng(0).random((N_ITEMS, N_STORES))
    for lv in ("style_region", "style", "category"):
        assert np.isclose(FC.aggregate(F, d, lv).sum(), F.sum())


def test_wape_and_bias():
    A = np.array([10.0, 10.0])
    assert FC.wape(np.array([12.0, 8.0]), A) == 0.2 and FC.bias(np.array([12.0, 8.0]), A) == 0.0
