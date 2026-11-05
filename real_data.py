"""Historical Danish large-fire study. Offline, no invented exposure or quotes.

Fits conditionally on the recorded loss >= 1m DKK. Main model: empirical body
and GPD tail at training q95, declared before inspecting the final holdout.
Annual event counts are observed counts, not exposure-normalized frequencies.
"""
import csv
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from analytics import tvar
from engine import Portfolio, Scenario, Treaty, recoveries

ROOT = Path(__file__).resolve().parent
COMMIT = "227fb56b8734bdb7c0327a41180e01d2ddaeaf26"
SOURCE = f"https://raw.githubusercontent.com/dutangc/CASdatasets/{COMMIT}/data/danishuni.rda"
CONTRACTS = [Treaty("No cover", lim=0, rn=0),
             Treaty("5 xs 5", ret=5, lim=5, rn=1),
             Treaty("15 xs 5", ret=5, lim=15, rn=1),
             Treaty("25 xs 10", ret=10, lim=25, rn=1),
             Treaty("50 xs 25", ret=25, lim=50, rn=1),
             Treaty("100 xs 50", ret=50, lim=100, rn=1)]
NEUTRAL = Scenario("1985 real DKK, undiscounted", 0, 0, 0)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path=None):
    """Row ID is source position, NOT a policy/event identity supplied by insurer.
    Same-day claims stay separate: a date is not a catastrophe event identifier.
    """
    path = Path(path) if path else ROOT / "data/danish_fire.csv"
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["source_row", "date", "loss_m_dkk_1985"]:
            raise ValueError("unexpected Danish CSV schema")
        rows = list(reader)
    if not rows:
        raise ValueError("empty Danish data")
    ids = [int(r["source_row"]) for r in rows]
    dates = [date.fromisoformat(r["date"]) for r in rows]
    losses = np.array([float(r["loss_m_dkk_1985"]) for r in rows])
    if ids != list(range(1, len(rows) + 1)):
        raise ValueError("source rows must be unique consecutive positions")
    if dates != sorted(dates) or dates[0] < date(1980, 1, 1) or dates[-1] > date(1990, 12, 31):
        raise ValueError("dates outside study window or not chronological")
    if np.any(~np.isfinite(losses)) or np.any(losses < 1):
        raise ValueError("finite losses >= recording threshold 1 required")
    return np.array([d.year for d in dates]), losses


def fit(losses, q=.95):
    x = np.asarray(losses, dtype=float)
    if x.ndim != 1 or len(x) < 100 or np.any(~np.isfinite(x)) or np.any(x < 1):
        raise ValueError("at least 100 finite thresholded observations required")
    if not .8 <= q <= .975:
        raise ValueError("tail threshold quantile outside supported range")
    logs = np.log(x)
    # Conditional lognormal likelihood: f(x) / P(X>=1). Ignoring the
    # truncation would bias both severity estimates and tail extrapolation.
    def nll(theta):
        mu, log_sig = theta
        sig = np.exp(log_sig)
        return -float((stats.norm.logpdf(logs, mu, sig) - logs
                       - stats.norm.logsf(0, mu, sig)).sum())
    result = optimize.minimize(nll, [logs.mean(), np.log(logs.std())],
                               method="L-BFGS-B", bounds=[(-12, 10), (-5, 3)])
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f"truncated lognormal fit failed: {result.message}")
    threshold = float(np.quantile(x, q))
    tail = x[x > threshold] - threshold
    if len(tail) < 20:
        raise ValueError("insufficient threshold exceedances")
    shape, _, scale = stats.genpareto.fit(tail, floc=0)
    if not np.isfinite(shape) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid fitted GPD")
    return dict(mu=float(result.x[0]), sigma=float(np.exp(result.x[1])),
                pareto_alpha=float(len(x) / logs.sum()), threshold=threshold,
                q=q, tail_n=len(tail), tail_weight=len(tail) / len(x),
                xi=float(shape), beta=float(scale))


def scores(train, test, params):
    """Mean proper log score; comparisons use identical held-out observations."""
    test = np.asarray(test)
    ln = stats.lognorm(params["sigma"], scale=np.exp(params["mu"]))
    u = params["threshold"]
    excess = test[test > u]
    result = dict(n=len(test),
                  truncated_ln=float(np.mean(ln.logpdf(test) - ln.logsf(1))),
                  pareto=float(np.mean(stats.pareto.logpdf(test, params["pareto_alpha"], scale=1))),
                  tail_n=len(excess))
    if len(excess):
        gp = stats.genpareto.logpdf(excess-u, params["xi"], scale=params["beta"])
        # An observation outside a fitted finite endpoint is evidence of
        # predictive failure, not a value to silently clip to a large loss.
        result.update(gpd_tail=None if not np.all(np.isfinite(gp)) else float(gp.mean()),
                      gpd_support_failures=int(np.sum(~np.isfinite(gp))),
                      ln_tail=float(np.mean(ln.logpdf(excess) - ln.logsf(u))))
    return result


def severity_ppf(uniforms, model, train, params):
    u = np.clip(uniforms, np.finfo(float).eps, 1-np.finfo(float).eps)
    if model == "Truncated lognormal":
        # Survival inverse is stable even when much untruncated mass is <1.
        ln = stats.lognorm(params["sigma"], scale=np.exp(params["mu"]))
        return ln.isf((1-u)*ln.sf(1))
    if model == "Pareto":
        return (1-u)**(-1/params["pareto_alpha"])
    if model != "Empirical + GPD":
        raise ValueError("unknown severity model")
    w = params["tail_weight"]
    body = np.sort(train[train <= params["threshold"]])
    tail = u > 1-w
    out = np.empty_like(u)
    body_index = np.minimum((u[~tail]/(1-w)*len(body)).astype(int), len(body)-1)
    out[~tail] = body[body_index]
    out[tail] = params["threshold"] + stats.genpareto.ppf(
        (u[tail]-(1-w))/w, params["xi"], scale=params["beta"])
    return out


def replay(years, losses, contracts=CONTRACTS):
    calendar = np.arange(int(years.min()), int(years.max()) + 1)
    idx = years - calendar[0]
    counts = np.bincount(idx, minlength=len(calendar))
    p = Portfolio(n=len(calendar), trend=0)
    result = []
    for contract in contracts:
        r = recoveries((idx, losses, counts), NEUTRAL, contract, p)
        for i, year in enumerate(calendar):
            result.append(dict(year=int(year), split="Train" if year <= 1987 else "Holdout",
                               treaty=contract.name, count=int(counts[i]),
                               gross=float(r["G"][i]), recovery=float(r["C"][i]),
                               net=float(r["N"][i])))
    return result


def simulate_models(counts, train, params, n=50000, seed=20261102):
    """Batch compound simulation; same counts/uniforms for all model challenges.
    Reuse the contract kernel. No premium, capital or current-money inference.
    """
    if not isinstance(n, int) or not 1000 <= n <= 200000:
        raise ValueError("simulation years must be integer in [1000, 200000]")
    lam = float(counts.mean())
    disp = max(0., float((counts.var(ddof=1)-lam)/lam**2))
    count_rng, loss_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    models = ["Empirical + GPD", "Truncated lognormal", "Pareto"]
    annual = {(m, c.name): [] for m in models for c in CONTRACTS}
    for batch in np.array_split(np.arange(n), int(np.ceil(n/1000))):
        size = len(batch)
        k = (count_rng.negative_binomial(1/disp, 1/(1+lam*disp), size)
             if disp > 0 else count_rng.poisson(lam, size))
        idx = np.repeat(np.arange(size), k)
        uniforms = loss_rng.random(len(idx))
        p = Portfolio(n=size, trend=0)
        for model in models:
            losses = severity_ppf(uniforms, model, train, params)
            for contract in CONTRACTS:
                r = recoveries((idx, losses, k), NEUTRAL, contract, p)
                annual[model, contract.name].append((r["G"], r["C"], r["N"]))
    rows = []
    for model in models:
        for contract in CONTRACTS:
            gross, ceded, net = [np.concatenate([b[i] for b in annual[model, contract.name]]) for i in range(3)]
            # Paired bootstrap retains gross/net annual dependence.
            rng = np.random.default_rng(73)
            differences = []
            for _ in range(120):
                ix = rng.integers(0, n, n)
                differences.append(tvar(gross[ix])-tvar(net[ix]))
            interval = np.quantile(differences, [.025, .975])
            rows.append(dict(model=model, treaty=contract.name,
                             mean_gross=float(gross.mean()), mean_net=float(net.mean()),
                             expected_recovery=float(ceded.mean()),
                             gross_tvar99=tvar(gross), net_tvar99=tvar(net),
                             tail_reduction=tvar(gross)-tvar(net),
                             exhaustion_probability=float(np.mean(np.isclose(ceded, contract.lim*(1+contract.rn)))) if contract.lim else 0.,
                             paired_mc_lower=float(interval[0]), paired_mc_upper=float(interval[1]),
                             annual_recovery_cap=contract.lim*(1+contract.rn)))
    return rows, dict(n=n, seed=seed, lam=lam, dispersion=disp,
                      count_model="Negative binomial MoM" if disp else "Poisson")


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build_real():
    years, losses = load()
    source = json.loads((ROOT/"data/danish_source.json").read_text(encoding="utf-8"))
    for name, expected in source["sha256"].items():
        if sha(ROOT/name) != expected:
            raise ValueError(f"source integrity check failed: {name}")
    mask = years <= 1987
    train, test = losses[mask], losses[~mask]
    params = fit(train)
    counts = np.array([(years[mask] == y).sum() for y in range(1980, 1988)])
    print("Real 1/3: training 1980–1987; frozen holdout 1988–1990", flush=True)
    rolling = []
    for target in [1985, 1986, 1987]:
        x, y = losses[years < target], losses[years == target]
        rolling.append(dict(year=target, **scores(x, y, fit(x))))
    thresholds = []
    for q in [.9, .925, .95, .975]:
        f = fit(train, q)
        thresholds.append({k: f[k] for k in ["q", "threshold", "tail_n", "xi", "beta"]})
    print("Real 2/3: year-block parameter bootstrap and common-random-number simulation", flush=True)
    rng = np.random.default_rng(91)
    blocks = [losses[years == y] for y in range(1980, 1988)]
    shapes, failures = [], 0
    for _ in range(200):
        x = np.concatenate([blocks[i] for i in rng.integers(0, 8, 8)])
        try:
            shapes.append(fit(x)["xi"])
        except ValueError:
            failures += 1
    if len(shapes) < 180:
        raise ValueError("more than 10% parameter bootstrap failures; review fits before publishing")
    rows, simulation = simulate_models(counts, train, params)
    # Independent seeds expose finite-simulation fragility without refitting.
    convergence = []
    for seed in [19, 83]:
        rr, _ = simulate_models(counts, train, params, n=10000, seed=seed)
        convergence.extend(dict(seed=seed, n=10000, **r) for r in rr if r["model"] == "Empirical + GPD")
    result = dict(version="3.0.0", source=source, observed_claims=len(losses),
                  training=dict(start=1980, end=1987, n=len(train)),
                  holdout=dict(start=1988, end=1990, n=len(test)),
                  params=params, holdout_scores=scores(train, test, params), rolling_scores=rolling,
                  threshold_stability=thresholds,
                  parameter_bootstrap=dict(draws=200, successful=len(shapes), failures=failures,
                      xi_lower=float(np.quantile(shapes, .025)), xi_upper=float(np.quantile(shapes, .975)),
                      note="Eight training calendar years resampled as blocks; threshold refitted. Shape interval only, not a predictive loss interval."),
                  simulation=simulation, rows=rows, convergence=convergence,
                  annual=replay(years, losses), contracts=[c.__dict__ for c in CONTRACTS],
                  limitations=[
                      "Recorded losses >=1 million DKK in 1985 prices only; missing smaller claims are not zero losses.",
                      "No policy exposure, earned premium, development triangles or actual market quotes. Count stationarity cannot be exposure-adjusted.",
                      "Source rows are claims, not verified catastrophe occurrences. Per-claim XL is a scenario; same-day claims are not merged.",
                      "Historical replay is undiscounted; losses already inflation-adjusted. Do not re-inflate or translate into current DKK.",
                      "Primary empirical-body/GPD model at training q95 is predeclared; holdout scores do not establish a universal winner.",
                      "Annual caps allow one reinstatement. Reinstatement premiums and economic purchase ranking are unavailable without quotes.",
                      "Finite-simulation TVaR and paired MC ranges condition on fitted parameters. Heavy tails, eight training years and no exposure remain material risks.",
                      "Historical data are a benchmark, not evidence of today's portfolio, current prices, regulatory capital or deployable underwriting decisions."])
    print("Real 3/3: exporting historical replay, evidence and provenance", flush=True)
    (ROOT/"data/real_results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    (ROOT/"assets/real_results.js").write_text("window.REAL_DATA = "+json.dumps(result, allow_nan=False)+";\n", encoding="utf-8")
    write_csv(ROOT/"data/historical_replay.csv", result["annual"])
    write_csv(ROOT/"data/real_model_comparison.csv", rows)
    from real_report import render
    (ROOT/"index.html").write_text(render(result), encoding="utf-8")
    inputs = ["real_data.py", "real_report.py", "engine.py", "analytics.py", "tools/prepare_danish.py", "DATA_SOURCES.md", "REAL_MODEL_CARD.md", "requirements-tested.txt", "data/danish_source.json", "data/danish_fire.csv", "data/raw/danishuni.rda", "assets/real_app.js", "assets/style.css"]
    outputs = ["index.html", "data/real_results.json", "assets/real_results.js", "data/historical_replay.csv", "data/real_model_comparison.csv"]
    manifest = {g: {p: sha(ROOT/p) for p in paths} for g, paths in [("inputs", inputs), ("outputs", outputs)]}
    (ROOT/"data/real_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Real-data build complete", flush=True)


if __name__ == "__main__":
    build_real()
