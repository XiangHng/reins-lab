# Observed-claims model card — v3

## Population and scope

Published Danish claims of at least 1 million DKK, already in 1985 prices. Frequencies are counts of recorded claims per calendar year; no policy exposure is available. One published row is a claim, not a verified multi-claim catastrophe occurrence. Contract applications are hypothetical per-claim XL. Source and conversion: [DATA_SOURCES.md](DATA_SOURCES.md).

The real study never borrows the synthetic sandbox's premium, GWP, inflation, payout or capital assumptions. It is a historical protection benchmark, not an economic purchase optimizer.

## Estimation and evaluation

1980–1987 estimation; 1988–1990 final holdout. Rolling checks forecast 1985–1987 using earlier data. The main model is an empirical body with a generalized Pareto tail above training q95. The tail probability equals the fraction strictly above the threshold, rather than an assumed exactly 5% when ties occur. q90/q92.5/q97.5 are sensitivity cases.

The lognormal objective sums `log f(x; mu,sigma) - log P(X>=1; mu,sigma)` for recorded losses. Simulation uses conditional survival `P(X>x)/P(X>=1)`. The Pareto challenger has lower bound 1 and MLE `alpha = n / sum(log(x))`. The GPD is fitted to positive threshold excesses with location fixed at zero. Tail scores condition both compared densities on the same training threshold. A finite-endpoint support failure is exported as an unsupported prediction, not clipped into a finite score.

## Counts and compound losses

Negative binomial method of moments on eight observed annual counts when variance exceeds mean; otherwise Poisson. Count and severity randomness have separate spawned seeds. All three severity models share counts and severity uniforms. Batches limit peak event-array memory.

There is no calibrated annual frequency/severity dependence, catastrophe clustering, spatial correlation, exposure growth or portfolio mix adjustment. Eight years do not identify long-run stationarity. Final holdout severity scores evaluate marginal severity; they do not validate the compound annual tail or frequency model.

## Contract arithmetic

Annual recovery is:

```
min(sum(min(max(claim - attachment, 0), limit)), limit * (1 + reinstatements))
```

Covered scenarios have one immediate amount-only reinstatement. No reinstatement premium is inferred. Claims remain in real 1985 DKK with zero additional trend and no discounting. No cover recovers zero. The same-day records remain separate; no hours clause or event grouping is inferred.

## Uncertainty and moments

- 50,000 simulated years per severity model; 120 paired annual resamples for `TVaR99(gross) - TVaR99(net)` at fixed parameters. This is a difference of tail means, not TVaR of recovery. It is conditional MC uncertainty only.
- 200 calendar-year block bootstraps refit the training threshold and estimate a tail-shape interval. They are not predictive loss intervals. At least 90% of fits must succeed before publishing, and failures are counted.
- Two new-seed 10,000-year runs challenge the primary fixed fit. These runs do not re-estimate historical parameters or establish real-world risk bounds.

The fitted Pareto has infinite variance. GPD xi >=0.5 implies infinite variance; xi >=1 implies infinite mean. The year-block xi interval crosses 0.5. Finite-simulation means and tail metrics can remain unstable for rare extremes. Low annual caps can make paired tail reduction almost constant even when uncertainty about gross loss is substantial.

## Validation and outstanding work

Independent historical arithmetic checks all 66 year/contract pairs. Source integrity, CSV/JSON/JS parity, conditional distribution support, contract caps and browser interactions are checked. Actual exposures, policy deductibles/limits, development, current quotes, business adoption and regulatory suitability have not been validated.

Before applying this to a current portfolio: obtain exposure denominators, verified event aggregation and developed losses; test nonstationarity and frequency/severity dependence; obtain actual quote and reinstatement terms; validate with underwriting and capital owners. No professional certification or production approval is implied.
