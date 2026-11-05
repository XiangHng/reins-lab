# Model review

## Interpretation of the real-data study

The historical replay answers a limited question: what would the stated per-claim contracts have recovered on the published claims? It does not require choosing a severity model. Changing the model in the dashboard changes the simulated loss statistics while leaving the observed replay unchanged.

The synthetic economic case answers a different question: how do fixed price indications, reinstatement charges, capital duration and risk constraints affect a hypothetical purchase? Its prices, premium base and loss experience are illustrative. They are not carried into the observed-claims study.

## Material modeling choices

| Choice | Reason | Remaining limitation |
|---|---|---|
| Likelihood conditional on recorded loss >=1m DKK | The observed sample excludes smaller claims | It does not recover the missing full claim population |
| Chronological holdout and rolling forecasts | Keep later observations out of estimation | Eleven calendar years do not represent current portfolio conditions |
| Empirical body with training-q95 GPD tail | Model recorded ordinary claims without imposing a parametric body | Tail estimates depend on a small set of exceedances and the threshold |
| Pareto and conditional-lognormal challengers | Expose the effect of extrapolation | Holdout likelihood does not validate the compound annual tail |
| Calendar-year block bootstrap | Preserve within-year count/severity association in parameter sensitivity | Only eight training years are available; this is not a predictive interval |
| Shared simulation counts and uniforms | Reduce numerical noise in model and contract comparisons | Parameter and structural uncertainty remain outside paired MC ranges |
| Per-claim XL with finite annual recovery | Match the information actually present in source rows | There is no verified catastrophe-event grouping or hours clause |
| No economic purchase ranking on real data | Actual quotes and exposure are absent | A transaction decision needs a portfolio-specific mandate and firm terms |

## Numerical results that need care

The Pareto challenger slightly improves the full-sample holdout log score while producing much larger simulated gross TVaR99. The fitted Pareto has infinite variance. GPD tail-shape uncertainty also crosses the infinite-variance boundary. Additional simulations reduce numerical error but cannot establish the correct tail distribution.

For low layers, near-certain annual exhaustion makes the paired tail-reduction interval narrow. This is consistent with the payment cap. It should not be interpreted as a narrow interval for gross TVaR or a robust economic benefit.

In the synthetic case, a tighter treaty design screen passes at the small simulation size but fails its independent larger-sample check. The failed check is retained. The main constrained choice is also provisional because parameter uncertainty extends beyond the illustrative tail ceiling.

## Validation boundary

Tests cover independent payment arithmetic, selected distribution identities, input handling, reproducibility and exported evidence. They do not establish current-market applicability. Exposure trends, developed ultimate losses, verified event definitions, frequency/severity dependence, firm quote terms and validation by a business owner would be needed before applying the model to an insurance portfolio.
