# Demand forecasting

Simulated year-round footwear: 120 styles x 30 stores x 182 weeks, with promotions, holidays, launches and stock-outs (3.5% of store-weeks sold out). Backtest: 4 rolling origins (weeks 156-174), horizons 1, 4 and 8 weeks. Errors are measured against TRUE demand, not capped sales. All data simulated.

## Accuracy (WAPE, lower is better) by hierarchy level, 4 weeks ahead

| Method | Style x store | Style x region | Style | Category | Bias (style x store) |
|---|---:|---:|---:|---:|---:|
| Naive (last week) | 91.3% | 38.1% | 29.5% | 18.0% | +6.3% |
| Seasonal naive (same week last year) | 85.8% | 36.4% | 28.3% | 10.4% | -10.2% |
| 8-week moving average | 70.3% | 33.0% | 26.9% | 20.8% | +5.7% |
| Holt-Winters on style totals, split to stores | 63.4% | 26.8% | 20.4% | 8.4% | -6.0% |
| Global LightGBM | 61.8% | 23.8% | 16.6% | 9.4% | -7.2% |
| Global LightGBM, stock-out weeks dropped as targets | 62.2% | 23.5% | 16.1% | 6.7% | -3.2% |
| *Noise floor: the TRUE mean demand as the forecast* | 61.0% | 21.3% | 12.4% | 3.5% | — |

At style x store level, weekly demand averages under 3 units, so even a perfect forecast of the mean has a large WAPE; the useful comparison is the gap to that floor, and accuracy at the levels planners act on.


## Accuracy by horizon (style x region WAPE)

| Method | 1 week | 4 weeks | 8 weeks |
|---|---:|---:|---:|
| Naive (last week) | 38.4% | 38.1% | 43.9% |
| Seasonal naive (same week last year) | 38.4% | 36.4% | 37.1% |
| 8-week moving average | 31.5% | 33.0% | 39.7% |
| Holt-Winters on style totals, split to stores | 27.2% | 26.8% | 29.4% |
| Global LightGBM | 22.6% | 23.8% | 24.1% |
| Global LightGBM, stock-out weeks dropped as targets | 22.2% | 23.5% | 24.3% |

## Stock-outs bias the forecast

Trained on raw sales, LightGBM under-forecast true demand by -7.2% at 4 weeks (against sales: -1.9%). Dropping sold-out weeks as training targets moved demand bias to -3.2%. Sold-out weeks record what was sold, not what customers wanted.

80% prediction intervals (quantile LightGBM, 4 weeks ahead, style x store) contained true demand 83% of the time.

## What accuracy is worth: stocking each store-week to the forecast (1 week ahead)

Stock = forecast + 1.28 x scaled Poisson s.d. (about a 90% service target). Cost = 1 per lost sale + 0.25 per unit left over. Benchmark: stocking to the true mean demand.

| Method | Cost vs. true-mean benchmark | Share of demand lost |
|---|---:|---:|
| Naive (last week) | +45% | 18.8% |
| Seasonal naive (same week last year) | +42% | 21.7% |
| 8-week moving average | +13% | 10.8% |
| Holt-Winters on style totals, split to stores | +5% | 11.8% |
| Global LightGBM | +1% | 10.4% |
| Global LightGBM, stock-out weeks dropped as targets | +2% | 9.4% |
| True mean demand (benchmark) | +0% | 8.2% |

## Note on leakage

A unit test that changes future weeks and checks that no feature moves caught one leak during
development: the store-size feature had been computed from all weeks, including the future. It is
now computed from history only, and the results above are from the corrected run.
