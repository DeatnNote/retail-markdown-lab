# retail-markdown-lab

Product-to-market decisions for an apparel retailer, end to end: **estimate demand from censored
sales history, decide how much to buy, pack and allocate it to stores (MILP), set markdowns, and
measure the policy with a store pilot**. Every step is scored against the true demand.

> **All data is simulated**: 10 independent retailers, each with 100 styles, 30 stores in 3 regions,
> 5 sizes and a 14-week season, plus two history seasons run under "current practice". Demand
> parameters (price elasticities, size curves, seasonality) are known, so every estimate and every
> policy can be checked against the truth. No real Gap Inc. or customer data is used.

![margin by policy](results/figures/margin_by_policy.png)

## Findings (full tables in [RESULTS.md](RESULTS.md); mean ± sd over 10 retailers)

| Step | Result |
|---|---|
| **Demand estimation** | Sold-out store-size-weeks enter the likelihood as "demand ≥ inventory". Elasticity error 0.10 with no bias, vs. 0.16 (biased toward inelastic) when stock-outs are ignored. A naive price regression gets the **sign** wrong (error 4.6), because markdowns happen when seasonal demand is already falling |
| **Buy depth** | Newsvendor on each unit's expected value (price in the week it is likely to sell, or salvage) bought 25% fewer units: **+16.2% ± 2.6% gross margin**, sell-through 73% → 84%, better in 10/10 retailers |
| **Prepack & allocation MILP** (Pyomo + HiGHS) | Up to 2 pack configurations per style and the number of packs per store: **+0.1%** on top. Size curves did differ by region, but once the buy was right-sized there was little left to gain |
| **Markdown optimization** | Exact optimum over every non-increasing price path, re-solved at weeks 5, 8 and 11 with an in-season re-forecast: **+4.0% ± 1.0%** on top, **+21.0% ± 3.0% in total**. It matched the optimizer given the TRUE demand parameters (+21.1%). Markdowns alone on current-practice inventory: +7.3% |
| **Where estimation errors hurt** | Naive elasticities (wrong sign) led to no markdowns at all: 29% of stock left over, 5 points less margin. Ignoring stock-outs barely changed the margin (+20.9%) |
| **Store pilot** | 100 randomized 15 vs. 15 store pilots of the markdown policy: a plain difference in means detected the true ~$4.5K per-store gain only 10% of the time (SE $20.9K). With CUPED on last season's store margin, SE was $1.2K and power 82%; 95% CIs covered the truth 91% of the time |

## Demand forecasting ([FORECASTING.md](FORECASTING.md))

A second simulator of year-round styles (120 styles x 30 stores x 182 weeks, promotions, holidays,
launches, stock-outs) backtests six forecasting methods over 4 rolling origins and 1-8 week horizons,
against TRUE demand:

* A global LightGBM (lags, same week last year, planned promotions, store and style attributes) had
  the lowest error at the levels planners use: **23.8% WAPE at style x region** 4 weeks ahead vs.
  26.8% for Holt-Winters and 33-38% for naive methods, against a noise floor of 21.3%.
* **Sold-out weeks bias forecasts low**: trained on raw sales, LightGBM under-forecast demand by 7.2%;
  dropping sold-out weeks as training targets cut that to 3.2%.
* 80% prediction intervals contained true demand 83% of the time.
* Stocking each store-week to the forecast cost 1-2% more than stocking to the true mean demand with
  LightGBM, 5% with Holt-Winters, and 42-45% with naive methods.

`python -m rml.forecast_study && python -m rml.forecast_report` (~6 minutes).

## Layout

| Path | Contents |
|---|---|
| `rml/sim.py` | Retailer simulator: demand with censoring by inventory, history under current practice, season engine with common random numbers |
| `rml/estimate.py` | Joint censored-Poisson MLE (item-season levels, weekly seasonality, store x size shares, item elasticities; analytic gradient), empirical-Bayes shrinkage, naive comparators |
| `rml/optimize.py` | Unit-value newsvendor; prepack/allocation MILP in Pyomo (HiGHS; any Pyomo solver such as Gurobi works); markdown model as both an exact enumerator and a Pyomo MILP (tested to agree) |
| `rml/policies.py` | Current practice vs. optimized policies; rolling markdown re-optimization with in-season re-forecast; store pilots |
| `rml/study.py`, `rml/report.py` | 10-retailer Monte Carlo study → `results/seed_*.json` → `RESULTS.md` |
| `sql/merch_reporting.sql` | DuckDB reporting: sell-through by category, stock-out rate by size and region, weeks of supply, markdown depth and timing |

## Run

```bash
pip install -r requirements.txt
pytest -q                       # 11 tests (censored MLE accuracy, MILP == brute force, pack constraints, SQL)
python -m rml.study             # ~30 min for 10 retailers -> results/seed_*.json (resumable)
python -m rml.report && python -m rml.charts
python -m rml.export            # one retailer's history as Parquet for the SQL in sql/
```

## Limitations

* Simulated demand. Real apparel adds substitution between styles and sizes, new styles with no
  history, store transfers, vendor minimums and promotions planned centrally.
* The markdown model plans on expected demand with national pricing, and current practice is a
  simple calendar rule; a real baseline would be a merchant's judgment.
* Margin excludes markdown labour, shipping and holding costs.
