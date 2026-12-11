"""
Decisions: how much to buy, how to pack and allocate it to stores, and when to mark it down.

All three use the estimated demand model (or the true one, for the oracle benchmark):
    weekly mean demand = level * curve[w] * offset[store, size] * N_STORES * price_ratio ** elasticity
with a lognormal multiplier for forecast error on the level.

  unit_values         expected value of the q-th unit at a store-size: the price in the week the q-th
                      customer arrives (if one does), else salvage. Later units sell later, at deeper
                      markdowns, or not at all, so each extra unit is worth less than the one before.
  buy_quantity        newsvendor per store-size: keep adding units while the next unit's expected
                      value exceeds its cost
  allocate_packs      MILP (Pyomo + HiGHS): choose up to 2 prepack configurations per item and how
                      many packs each store gets, maximising the expected value of the units shipped
  markdown            re-solved at weeks 5, 8 and 11: one price level per remaining week, never going
                      back up, maximising revenue + salvage of the remaining stock. Solved EXACTLY by
                      scoring every non-decreasing markdown path (at most 3,003 per item), vectorised
                      over items. The same model is also written as a Pyomo MILP (markdown_milp); a
                      test checks both give the same optimum. Enumeration is used in the simulation
                      because it is ~100x faster for this size.
"""
import itertools

import numpy as np
import pyomo.environ as pe
from scipy.stats import poisson

from .sim import COST_RATE, N_SIZES, N_STORES, SALVAGE_RATE, STANDARD_PACK

PACKS = {"standard_12221": np.array([1, 2, 2, 2, 1]), "small_22211": np.array([2, 2, 2, 1, 1]),
         "large_11222": np.array([1, 1, 2, 2, 2]), "core_02321": np.array([0, 2, 3, 2, 1])}
MAX_PACK_TYPES = 2
CHECKPOINTS = (4, 7, 10)                       # 0-indexed weeks 5, 8, 11
SOLVER = "appsi_highs"                         # any MILP solver Pyomo supports (e.g. "gurobi") works here


def _solver():
    return pe.SolverFactory(SOLVER)


def forecast_multipliers(sd, n=41):
    """Deterministic quadrature points for a lognormal forecast-error multiplier (mean = exp(sd^2/2))."""
    q = (np.arange(n) + 0.5) / n
    from scipy.stats import norm
    return np.exp(norm.ppf(q) * sd)


def unit_values(model, i, full_price, price_path, qmax, n_mult=11):
    """(stores, sizes, qmax) expected value (revenue or salvage) of the 1st..qmax-th unit."""
    eps = model["elasticity"][i]
    weekly = np.exp(model["log_level"][i]) * model["curve"] * price_path ** eps          # per unit offset
    lam_w = model["offsets"][:, :, None] * N_STORES * weekly[None, None, :]              # stores x sizes x weeks
    cum = np.cumsum(lam_w, -1)
    mult = forecast_multipliers(model["forecast_sd"], n_mult)
    q = np.arange(qmax)                                                                  # unit q+1 sells if N >= q+1
    # P(N_through_week_w >= q+1) = sf(q, cum_w), averaged over forecast error
    p_by = np.zeros(cum.shape[:2] + (cum.shape[2], qmax))
    for m in mult:
        p_by += poisson.sf(q[None, None, None, :], m * cum[..., None])
    p_by /= len(mult)
    arrive = np.diff(np.concatenate([np.zeros(p_by.shape[:2] + (1, qmax)), p_by], 2), axis=2)   # P(q-th arrival in week w)
    price = full_price * price_path
    revenue = (arrive * price[None, None, :, None]).sum(2)
    sold = p_by[:, :, -1, :]
    return revenue + SALVAGE_RATE * full_price * (1 - sold)


def season_lambda(model, i, price_path):
    """Season demand per store x size for item i under a price path (mean of forecast multiplier = 1)."""
    eps = model["elasticity"][i]
    return np.exp(model["log_level"][i]) * model["offsets"] * N_STORES * (model["curve"] * price_path ** eps).sum()


def buy_quantity(model, i, full_price, price_path, qmax=None):
    """Newsvendor per store-size on expected unit values. Returns (total units, store x size targets)."""
    lam = season_lambda(model, i, price_path)
    qmax = qmax or int(np.ceil(lam.max() * 3 + 10))
    val = unit_values(model, i, full_price, price_path, qmax)
    q = (val > COST_RATE * full_price).sum(-1)               # values decrease in q, so count = cut-off
    return int(q.sum()), q


def allocate_packs(model, i, total_units, price_path, full_price, nmax=None):
    """MILP. Returns (stores x sizes units, chosen pack names)."""
    lam = season_lambda(model, i, price_path)
    if nmax is None:                       # enough packs for the busiest store, with headroom
        nmax = int(np.ceil(1.6 * lam.sum(1).max() / 8)) + 2
    qmax = int(nmax * max(p.max() for p in PACKS.values())) + 1
    v = unit_values(model, i, full_price, price_path, qmax)
    ecum = np.concatenate([np.zeros((N_STORES, N_SIZES, 1)), np.cumsum(v, -1)], -1)   # value of first q units
    names = list(PACKS)
    val = np.zeros((N_STORES, len(names), nmax + 1))
    for k, nm in enumerate(names):
        r = PACKS[nm]
        for n in range(nmax + 1):
            val[:, k, n] = ecum[:, np.arange(N_SIZES), n * r].sum(1)
    # units left at the DC are worth salvage only
    salv = SALVAGE_RATE * full_price
    m = pe.ConcreteModel()
    m.S, m.K, m.N = pe.RangeSet(0, N_STORES - 1), pe.RangeSet(0, len(names) - 1), pe.RangeSet(1, nmax)
    m.x = pe.Var(m.S, m.K, m.N, domain=pe.Binary)
    m.w = pe.Var(m.K, domain=pe.Binary)
    m.obj = pe.Objective(expr=sum((val[s, k, n] - salv * n * int(PACKS[names[k]].sum())) * m.x[s, k, n]
                                  for s in m.S for k in m.K for n in m.N), sense=pe.maximize)
    m.one = pe.Constraint(m.S, rule=lambda m, s: sum(m.x[s, k, n] for k in m.K for n in m.N) <= 1)
    m.link = pe.Constraint(m.S, m.K, rule=lambda m, s, k: sum(m.x[s, k, n] for n in m.N) <= m.w[k])
    m.types = pe.Constraint(expr=sum(m.w[k] for k in m.K) <= MAX_PACK_TYPES)
    m.supply = pe.Constraint(expr=sum(n * int(PACKS[names[k]].sum()) * m.x[s, k, n] for s in m.S for k in m.K for n in m.N) <= total_units)
    _solver().solve(m)
    units = np.zeros((N_STORES, N_SIZES), int)
    used = set()
    for s in range(N_STORES):
        for k in range(len(names)):
            for n in range(1, nmax + 1):
                if pe.value(m.x[s, k, n]) > 0.5:
                    units[s] = n * PACKS[names[k]]
                    used.add(names[k])
    return units, sorted(used)


def proportional_standard(total_units, traffic):
    from .sim import proportional_allocation
    return proportional_allocation(total_units, traffic, STANDARD_PACK)


# ---------------------------------------------------------------- markdowns
def markdown_milp(demand, price, inventory, salvage, start_level):
    """
    Batch of independent items. demand: (items, R, L) expected units at each level for the R
    remaining weeks; price: (items, L) unit price at each level; inventory: (items,);
    start_level: (items,) current level index (prices never go back up).
    Returns level index per item and remaining week (items, R).
    """
    n, R, L = demand.shape
    m = pe.ConcreteModel()
    m.I, m.W, m.L = pe.RangeSet(0, n - 1), pe.RangeSet(0, R - 1), pe.RangeSet(0, L - 1)
    m.y = pe.Var(m.I, m.W, m.L, domain=pe.Binary)
    m.s = pe.Var(m.I, m.W, m.L, domain=pe.NonNegativeReals)
    m.obj = pe.Objective(expr=sum((price[i, l] - salvage[i]) * m.s[i, w, l] for i in m.I for w in m.W for l in m.L),
                         sense=pe.maximize)
    m.one = pe.Constraint(m.I, m.W, rule=lambda m, i, w: sum(m.y[i, w, l] for l in m.L) == 1)
    m.cap = pe.Constraint(m.I, m.W, m.L, rule=lambda m, i, w, l: m.s[i, w, l] <= demand[i, w, l] * m.y[i, w, l])
    m.inv = pe.Constraint(m.I, rule=lambda m, i: sum(m.s[i, w, l] for w in m.W for l in m.L) <= inventory[i])
    m.mono = pe.Constraint(m.I, m.W, rule=lambda m, i, w: sum(l * m.y[i, w, l] for l in m.L) >=
                           (sum(l * m.y[i, w - 1, l] for l in m.L) if w > 0 else int(start_level[i])))
    _solver().solve(m)
    out = np.zeros((n, R), int)
    for i in range(n):
        for w in range(R):
            out[i, w] = max(range(L), key=lambda l: pe.value(m.y[i, w, l]))
    return out


_PATHS = {}


def _paths(R, L):
    if (R, L) not in _PATHS:
        _PATHS[(R, L)] = np.array(list(itertools.combinations_with_replacement(range(L), R)))
    return _PATHS[(R, L)]


def markdown_exact(demand, price, inventory, salvage, start_level):
    """Same inputs/outputs as markdown_milp; exact by enumeration of all non-decreasing paths."""
    n, R, L = demand.shape
    P = _paths(R, L)                                                   # paths x R
    d = demand[:, np.arange(R)[None, :], P]                             # items x paths x R
    cum = np.minimum(np.cumsum(d, -1), inventory[:, None, None])
    sales = np.diff(np.concatenate([np.zeros(cum.shape[:2] + (1,)), cum], -1), axis=-1)
    margin = price[:, P] - salvage[:, None, None]                       # items x paths x R
    val = (sales * margin).sum(-1)
    val[P[None, :, 0] < start_level[:, None]] = -np.inf
    return P[np.argmax(val, 1)]


def brute_force_markdown(demand, price, inventory, salvage, start_level):
    """Exact search over all non-decreasing level paths (for testing the MILP on small cases)."""
    R, L = demand.shape
    best, best_path = -np.inf, None
    for path in itertools.combinations_with_replacement(range(start_level, L), R):
        left, val = inventory, 0.0
        for w, l in enumerate(path):
            s = min(demand[w, l], left)
            val += (price[l] - salvage) * s
            left -= s
        if val > best:
            best, best_path = val, path
    return best, np.array(best_path)


def markdown_value(demand, price, inventory, salvage, path):
    left, val = inventory, 0.0
    for w, l in enumerate(path):
        s = min(demand[w, l], left)
        val += (price[l] - salvage) * s
        left -= s
    return val
