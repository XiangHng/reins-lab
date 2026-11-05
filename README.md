# ReinsLab

Reinsurance analytics using historical fire claims, extreme-value models and explicit coverage limits.

The main study uses 2,167 Danish fire claims collected by Copenhagen Re and distributed through CASdatasets. It fits severity models on 1980–1987, evaluates them on 1988–1990, and compares historical and simulated recoveries under six coverage alternatives. A separate synthetic case examines quote economics and capital duration.

![ReinsLab dashboard](docs/images/dashboard.png)

## Run the dashboard

Open **[index.html](index.html)** in a browser. The dashboard works offline; it does not require a server, API key or external JavaScript libraries. The [PDF report](Decision-Memo-v3.pdf) contains the same study in printable form.

## Main finding

The Pareto and conditional lognormal models have similar holdout log scores, but their extreme annual-loss estimates differ substantially:

| Severity model | Holdout mean log score | Simulated gross annual TVaR99, m DKK |
|---|---:|---:|
| Conditional lognormal | -1.574 | 1,001.02 |
| Pareto | -1.564 | 8,476.32 |
| Empirical body + GPD tail | Not scored over the full distribution | 1,149.20 |

These are conditional estimates from 50,000 simulated years per model, not observed 100-year outcomes. The GPD year-block bootstrap interval for the shape parameter crosses 0.5, the infinite-variance boundary. Good fit on ordinary claims leaves considerable uncertainty about rare extremes.

Low-attaching reinsurance layers also tend to exhaust their annual recovery caps. A narrow interval for tail reduction can therefore reflect the contractual cap rather than confidence in the gross loss model.

## Study design

- **Observed data:** 2,167 claim dates and loss amounts; 1,504 training claims and 663 holdout claims. Amounts are million DKK in 1985 prices.
- **Severity:** threshold-conditioned lognormal and Pareto fits; an empirical body with a GPD above training q95. Additional thresholds test sensitivity.
- **Validation:** chronological holdout, three rolling forecasts, 200 training-year block bootstrap fits and independent simulation seeds.
- **Coverage:** six alternatives, including no cover; per-claim XL with one reinstatement and finite annual limits. Historical payments are independently checked for all 66 year/coverage pairs.
- **Simulation:** three severity models, 50,000 years each, shared annual counts and severity quantiles, and paired Monte Carlo ranges for tail reduction.

The observations are claims, not verified catastrophe events. Exposure, earned premium, claim development and actual reinsurance quotes are unavailable. The real-data study measures protection under stated assumptions; it does not estimate current market prices or regulatory capital. [Methods](REAL_MODEL_CARD.md) · [Data provenance](DATA_SOURCES.md) · [Model review](REVIEW.md).

## Reproduce

Use Python 3.14 and Node.js 24 for the tested environment. NumPy, SciPy and pytest are the only core Python dependencies. The observed snapshot is included, so a normal build needs no network access or R installation.

```sh
python -m venv .venv
# Activate: .venv\Scripts\activate on Windows, or source .venv/bin/activate on macOS/Linux
pip install -r requirements-tested.txt
python -m pytest -q
python real_data.py
python validate_real.py
python validate_artifacts.py
node test_real_site.cjs
node test_site.cjs
```

`real_data.py` rebuilds the main study, homepage and evidence manifest. `build.py` rebuilds the separate synthetic economic case. The two input datasets remain separate.

To reproduce conversion from the pinned upstream R object:

```sh
pip install -r requirements-data.txt
python tools/prepare_danish.py
```

The raw object is included. Add `--download` to retrieve and verify the same upstream snapshot. See [DATA_SOURCES.md](DATA_SOURCES.md) for attribution, units and conversion details.

## Project map

| Entry | Purpose |
|---|---|
| [real_data.py](real_data.py) | Conditional severity fitting, holdout scoring, historical replay and compound simulation |
| [engine.py](engine.py) / [analytics.py](analytics.py) | Contract payments, treaty economics and statistical comparisons |
| [real_report.py](real_report.py) / [assets](assets) | Generated report and offline dashboard |
| [data](data) | Observed snapshot, results, historical recoveries and SHA-256 manifests |
| [synthetic.html](synthetic.html) / [report.html](report.html) | Synthetic quote, recovery-stress and capital-proxy example |
| [MODEL_CARD.md](MODEL_CARD.md) | Assumptions and equations for both studies |
| [QA_RESULTS.md](QA_RESULTS.md) | Executed checks and environment |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Browser checks, static hosting and release verification |

The validation workflow runs on pushes and pull requests. Local results are recorded in the QA report; a hosted CI result is only available after the repository is published and the workflow runs.

## Data and reuse

The Danish dataset is attributed to Copenhagen Re / Mette Rytgaard and CASdatasets maintainers Christophe Dutang and Arthur Charpentier. The bundled snapshot retains the package's GPL-2.0-or-later declaration and [license text](data/COPYING). See [NOTICE.md](NOTICE.md) for the distinction between third-party data and project code.
