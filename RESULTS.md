# Results

10 independent simulated retailers (100 styles, 30 stores, 5 sizes, 14-week season). For each one, demand is estimated from two history seasons, the new season is planned, and every policy is played out against the TRUE demand with identical random draws. Mean ± sd across retailers. All data simulated.

## 1. Estimating demand from censored history

| Estimator | Elasticity MAE | Bias |
|---|---:|---:|
| Naive: log sales on log price per item | 4.557 ± 0.143 | +4.557 ± +0.143 |
| Poisson model with seasonality, stock-outs ignored | 0.155 ± 0.012 | +0.089 ± +0.019 |
| Poisson model with seasonality and censoring | 0.103 ± 0.007 | -0.002 ± +0.018 |
| ... + empirical-Bayes shrinkage to category | 0.099 ± 0.007 | -0.007 ± +0.019 |

True elasticities range about -3.5 to -0.3 (category means -1.1 to -2.0). Size-curve error (mean absolute error in size share): 0.0105 ± 0.0007 from early-week sales vs 0.0035 ± 0.0002 inside the censored model. Largest error in the estimated seasonal index: 0.018 ± 0.003.

The naive regression gets the SIGN wrong: markdowns happen late in the season when demand is already falling, so lower prices line up with lower sales. Ignoring stock-outs makes items look less price-sensitive, because the extra demand a discount creates is capped by inventory. Shrinkage helps only slightly here because two seasons of weekly store data already pin most items down.

## 2. Season gross margin by policy (vs. current practice)

| Policy | Margin change | Retailers improved | Sell-through | Leftover units (share of buy) | Avg discount on units sold |
|---|---:|---:|---:|---:|---:|
| Current practice: buy 1.1x forecast, standard packs by traffic, 30%/50% markdowns at weeks 8/11 | — | — | 73.4% ± 1.6% | 26.6% ± 1.6% | 17.0% ± 0.5% |
| + newsvendor buy depth | +16.2% ± +2.6% | 10/10 | 84.3% ± 1.3% | 15.7% ± 1.3% | 13.8% ± 0.4% |
| + prepack & allocation MILP | +16.3% ± +2.6% | 10/10 | 84.3% ± 1.3% | 15.7% ± 1.3% | 13.8% ± 0.4% |
| + optimized markdowns (full system) | +21.0% ± +3.0% | 10/10 | 86.9% ± 1.3% | 13.1% ± 1.3% | 14.7% ± 0.9% |
| *Ablations* | | | | | |
| Optimized markdowns only (current buy & allocation) | +7.3% ± +1.6% | 10/10 | 83.0% ± 1.7% | 17.0% ± 1.7% | 23.6% ± 1.5% |
| Full system, markdowns without in-season re-forecast | +20.6% ± +2.9% | 10/10 | 85.1% ± 1.4% | 14.9% ± 1.4% | 13.2% ± 0.8% |
| Full system, elasticities that ignore stock-outs | +20.9% ± +2.9% | 10/10 | 86.1% ± 1.7% | 13.9% ± 1.7% | 14.0% ± 1.1% |
| Full system, naive regression elasticities | +15.7% ± +2.9% | 10/10 | 71.0% ± 1.4% | 29.0% ± 1.4% | 0.0% ± 0.0% |
| Full system, markdowns with TRUE demand parameters (upper bound) | +21.1% ± +3.1% | 10/10 | 87.0% ± 1.5% | 13.0% ± 1.5% | 14.7% ± 1.4% |

Step by step: newsvendor buy +16.2% ± +2.6%; pack MILP on top +0.1% ± +0.1%; optimized markdowns on top +4.0% ± +1.0%. The estimated-model markdowns capture 100% ± 13% of the gain available with perfect knowledge of demand.

## 3. What the markdown optimizer does differently

| Items | First markdown week (optimized; rule = week 8) | Margin gain vs rule, per retailer |
|---|---:|---:|
| most price-sensitive | 12.8 | $77,212 |
| middle | 7.4 | $381 |
| least price-sensitive | 6.9 | $57,425 |

The optimizer starts markdowns EARLY on the least price-sensitive items (likely because a late discount barely moves them, so excess stock has to be worked down over more weeks) and holds the most price-sensitive items at full price much longer (week 15 = never marked down), likely because a short, late discount is enough to clear them. A single 30%/50% calendar treats both groups the same.

Prepack configurations chosen by the allocation MILP (items x retailers): large_11222+standard_12221 (631), core_02321+standard_12221 (369). Despite stock-out rates that differ by size and region in the history, smarter packs added only about 0.1% margin once the buy itself was right-sized: most of the value is in how much to buy and when to mark down.

## 4. Measuring the markdown policy with a store pilot

100 randomized pilots (10 per retailer): 15 of 30 stores get optimized markdowns, 15 keep the rule. Outcome: store season margin. Truth: the same treated stores under the rule, with identical random draws.

| | Diff. in means | CUPED (last season's store margin) |
|---|---:|---:|
| Mean estimate per store | $3,569 | $4,215 |
| Mean true effect per store | $4,499 | $4,499 |
| Mean standard error | $20,904 | $1,196 |
| 95% CI covers truth | 91% | 91% |
| Significant at 5% (power) | 10% | 82% |

CUPED cut the standard error by 94%: store traffic explains most of the variation in store margin, so last season's margin is a strong covariate. Without it, a 30-store pilot would almost never detect a real 4-5% margin gain. Coverage is a little under 95% with only 15 stores per arm; t-based intervals (df ~ 28) would widen them by about 5%.

