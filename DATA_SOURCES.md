# Danish large-fire claims: provenance and scope

The primary study uses **2,167 observed Danish large-fire claims from 1980–1990**, collected at Copenhagen Reinsurance and supplied by Mette Rytgaard. CASdatasets documents the losses as million DKK, already adjusted to 1985 prices. See the [maintainers' documentation](https://dutangc.github.io/CASdatasets/reference/danish.html) and [evir documentation](https://search.r-project.org/CRAN/refmans/evir/html/danish.html).

The raw `danishuni.rda` is retained verbatim from CASdatasets commit `227fb56b8734bdb7c0327a41180e01d2ddaeaf26`. The source record in `data/danish_source.json` includes the exact URL, download date, conversion procedure and SHA-256 hashes. `data/raw/CASdatasets-DESCRIPTION` retains package authorship and its GPL (>=2) license declaration. This does not imply endorsement by the data originator or package maintainers. Retain these notices and check upstream terms when redistributing.

`tools/prepare_danish.py` converts the R Date (days since 1970-01-01) to an ISO date and preserves every loss as a round-trip float64 string. `source_row` identifies position in the published object; it is not an insurer-supplied claim or catastrophe ID. Multiple records on the same day are retained, never deduplicated by date. Conversion does not generate, interpolate, inflate or fit claim amounts.

The observed minimum is 1m DKK. All severity models explicitly condition on recorded losses >=1m; smaller claims and underlying policy exposures are unavailable. Annual counts measure the recorded sample, not exposure-normalized frequencies. Do not infer that subthreshold losses are zero. Do not use the data to calibrate a full portfolio loss ratio, current quote or catastrophe occurrence cover.

Split: training 1980–1987; frozen final holdout 1988–1990. Rolling one-year checks use only earlier years. Training q95 defines the primary empirical-body/GPD model; q90/q92.5/q97.5 are sensitivity checks. Final holdout is a historical benchmark, not prospective validation of current insurance business.

Raw claims, historical arithmetic and stochastic extrapolation remain separate exports. `historical_replay.csv` is deterministic contract arithmetic on published claims. `real_model_comparison.csv` is simulated conditional on estimated parameters and hypothetical per-claim limits. No simulated amount is represented as an observed claim. `synthetic.html` and its evidence are a separately labeled synthetic economic exercise.

The upstream package citation is: Dutang, C. and Charpentier, A. (2026), *CASdatasets: Insurance datasets*, version 1.2-1, DOI [10.57745/P0KHAG](https://doi.org/10.57745/P0KHAG). The GPL version 2 text is included in [data/COPYING](data/COPYING); the upstream declaration permits version 2 or later. See [NOTICE.md](NOTICE.md) for separate project-code and third-party-data notices.
