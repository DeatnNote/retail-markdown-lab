import warnings

import numpy as np
import pytest

from rml import optimize as O
from rml.sim import N_ITEMS, N_SIZES, N_STORES, Season, history, make_world, planning_forecast, proportional_allocation

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def world_and_fit():
    from rml.estimate import fit_all
    w = make_world(1)
    h = history(w, planning_forecast(w))
    return w, h, fit_all(h)


def test_sales_never_exceed_inventory_and_crn():
    w = make_world(0)
    inv = np.full((N_ITEMS, N_STORES, N_SIZES), 5)
    a, b = Season(w, 2, inv, 0), Season(w, 2, inv, 0)
    for _ in range(14):
        a.step(np.ones(N_ITEMS))
        b.step(np.ones(N_ITEMS))
    assert (a.sales.sum(-1) <= inv).all() and (a.inv >= 0).all()
    assert np.array_equal(a.sales, b.sales)                     # same seed -> same draws


def test_proportional_allocation_ships_whole_packs():
    u = proportional_allocation(803, np.array([1.0, 2.0, 1.0]))
    assert u.sum() == 800 and (u % np.array([1, 2, 2, 2, 1]) == 0).all()


def test_censored_mle_recovers_elasticities(world_and_fit):
    w, _, E = world_and_fit
    e = E["items"].sort_values("item_id")
    true = w["items"].elasticity.to_numpy()
    err = e.elasticity_shrunk.to_numpy() - true
    assert abs(err.mean()) < 0.05 and np.abs(err).mean() < 0.15
    # ignoring censoring biases elasticities toward zero; a naive regression is far off
    assert (e.elasticity_ignore_censoring.to_numpy() - true).mean() > 0.05
    assert np.abs(e.elasticity_naive.to_numpy() - true).mean() > 1.0
    assert np.abs(E["curve"] - w["season"]).max() < 0.1


def test_markdown_enumeration_matches_milp_and_brute_force():
    rng = np.random.default_rng(0)
    R = 5
    lv = 1 - np.array([0, .2, .3, .4, .5, .6])
    for _ in range(3):
        base = rng.uniform(20, 60, R) * np.linspace(1, 0.4, R)
        eps = rng.uniform(-2.5, -0.8)
        demand = base[:, None] * lv[None, :] ** eps
        price = 50 * lv
        inv, salv, start = float(rng.uniform(80, 250)), 6.0, int(rng.integers(0, 2))
        best, _ = O.brute_force_markdown(demand, price, inv, salv, start)
        ex = O.markdown_exact(demand[None], price[None], np.array([inv]), np.array([salv]), np.array([start]))[0]
        milp = O.markdown_milp(demand[None], price[None], np.array([inv]), np.array([salv]), np.array([start]))[0]
        assert np.isclose(O.markdown_value(demand, price, inv, salv, ex), best)
        assert np.isclose(O.markdown_value(demand, price, inv, salv, milp), best, rtol=1e-6)
        assert (np.diff(ex) >= 0).all() and ex[0] >= start


def test_newsvendor_buys_less_when_margin_is_thin(world_and_fit):
    from rml import policies as P
    w, _, E = world_and_fit
    M = P.estimated_model(E)
    path = 1 - P.RULE
    q_hi, _ = O.buy_quantity(M, 0, 99.99, path)
    old = O.COST_RATE
    try:
        O.COST_RATE = 0.7
        q_lo, _ = O.buy_quantity(M, 0, 99.99, path)
    finally:
        O.COST_RATE = old
    assert q_lo < q_hi


def test_pack_milp_respects_supply_and_pack_types(world_and_fit):
    from rml import policies as P
    w, _, E = world_and_fit
    M = P.estimated_model(E)
    units, used = O.allocate_packs(M, 3, 400, 1 - P.RULE, 49.99)
    assert units.sum() <= 400 and 1 <= len(used) <= O.MAX_PACK_TYPES
    for s in range(N_STORES):
        if units[s].sum():
            assert any((units[s] % np.where(O.PACKS[p] > 0, O.PACKS[p], 1) == 0).all() and
                       len(set((units[s][O.PACKS[p] > 0] / O.PACKS[p][O.PACKS[p] > 0]).round(6))) == 1 for p in used)


def test_reporting_sql_runs(tmp_path):
    import os
    from rml.warehouse import connect, queries, run
    w = make_world(2)
    h = history(w, planning_forecast(w))
    os.makedirs(tmp_path / "data")
    h.drop(columns=["category", "full_price"]).to_parquet(tmp_path / "data/sales_weekly.parquet", index=False)
    w["items"][["item_id", "category", "full_price"]].to_parquet(tmp_path / "data/items.parquet", index=False)
    w["stores"][["store_id", "region"]].to_parquet(tmp_path / "data/stores.parquet", index=False)
    con = connect(tmp_path)
    for q in queries():
        assert len(run(con, q)) > 0
    st = run(con, "sell_through_by_category")
    assert (st.cum_sell_through <= 1 + 1e-9).all()
