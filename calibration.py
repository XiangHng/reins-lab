"""Transparent synthetic experience study. No real insurer data or calibration."""
import csv
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy import stats
from engine import Portfolio, simulate


def generate(path):
    p = Portfolio(n=40, seed=20261013)
    idx, sev, counts = simulate(p)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year", "occurrence_id", "ultimate_loss_m", "source"])
        for year in range(40):
            events = sev[idx == year]
            if not len(events):
                w.writerow([year + 1, "", 0, "SYNTHETIC_ZERO_EVENT_YEAR"])
            for j, loss in enumerate(events):
                w.writerow([year + 1, f"Y{year+1}-E{j+1}", f"{loss:.12g}", "SYNTHETIC"])


def read_experience(path):
    with Path(path).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("experience file is empty")
    keys = [(r["year"], r["occurrence_id"]) for r in rows if r["occurrence_id"]]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate occurrence IDs within year")
    years = np.array([int(r["year"]) for r in rows])
    losses = np.array([float(r["ultimate_loss_m"]) for r in rows])
    if np.any(~np.isfinite(losses)) or np.any(losses < 0) or np.any(years < 1):
        raise ValueError("invalid years or losses")
    if np.any([bool(r['occurrence_id']) != (loss > 0) for r, loss in zip(rows, losses)]):
        raise ValueError("positive loss requires occurrence ID; zero-event marker must be zero")
    for year in np.unique(years):
        yr = losses[years == year]
        if np.any(yr == 0) and len(yr) != 1:
            raise ValueError("zero-event marker cannot coexist with events")
    if not np.array_equal(np.unique(years), np.arange(1, years.max() + 1)):
        raise ValueError("all exposure years, including zero-event years, must be present")
    return years, losses


def fit_log_normal(counts, losses, template=Portfolio()):
    if len(counts) < 3 or len(losses) < 10 or np.any(losses <= 0):
        raise ValueError("insufficient positive experience")
    lam = float(np.mean(counts))
    disp = max(0., float((np.var(counts, ddof=1) - lam) / lam**2))
    logs = np.log(losses)
    return replace(template, freq="nb" if disp > 0 else "po", lam=lam,
                   disp=disp, sev="ln", mu=float(logs.mean()), sig=float(logs.std(ddof=0)))


def study(path, template=Portfolio()):
    years, losses = read_experience(path)
    # Chronological 30/10 split. Nominal ultimate losses; no censoring or trends
    # in this synthetic exercise. A real adapter must address those explicitly.
    cut = int(.75 * years.max())
    train_counts = np.array([np.sum((years == y) & (losses > 0)) for y in range(1, cut + 1)])
    test_counts = np.array([np.sum((years == y) & (losses > 0)) for y in range(cut + 1, years.max() + 1)])
    train = losses[(years <= cut) & (losses > 0)]
    test = losses[(years > cut) & (losses > 0)]
    fitted = fit_log_normal(train_counts, train, template)
    poisson_ll = float(stats.poisson.logpmf(train_counts, fitted.lam).sum())
    if fitted.disp > 0:
        size = 1 / fitted.disp
        nb_ll = float(stats.nbinom.logpmf(train_counts, size, size / (size + fitted.lam)).sum())
        nb_aic = 4 - 2 * nb_ll
    else:
        nb_aic = None
    shape, _, scale = stats.gamma.fit(train, floc=0)
    ln_ll = stats.lognorm.logpdf(test, fitted.sig, scale=np.exp(fitted.mu))
    ga_ll = stats.gamma.logpdf(test, shape, scale=scale)
    u = float(np.quantile(train, .95))
    tail = train[train >= u]
    tail_alpha = float(len(tail) / np.log(tail / u).sum())
    rng=np.random.default_rng(71)
    if fitted.disp>0:
        size=1/fitted.disp
        predictive_counts=rng.negative_binomial(size,size/(size+fitted.lam),(20000,len(test_counts)))
    else:
        predictive_counts=rng.poisson(fitted.lam,(20000,len(test_counts)))
    prediction_range=np.quantile(predictive_counts.mean(axis=1),[.025,.975])
    report = dict(source="SYNTHETIC, generated with seed 20261013; NOT market evidence",
                  training_years=cut, holdout_years=int(years.max() - cut),
                  training_occurrences=len(train), holdout_occurrences=len(test),
                  estimates=dict(lam=fitted.lam, disp=fitted.disp, mu=fitted.mu, sig=fitted.sig),
                  poisson_aic=2 - 2 * poisson_ll, nb_mom_aic=nb_aic,
                  frequency_method="Method of moments; AIC diagnostic uses plug-in estimates, not optimized NB MLE",
                  holdout_mean_count=float(test_counts.mean()),
                  holdout_mean_count_predictive_lower=float(prediction_range[0]),
                  holdout_mean_count_predictive_upper=float(prediction_range[1]),
                  holdout_frequency_note="Conditional process-only predictive range; ignores estimation error; 10-year mean can differ materially from fitted 30-year mean",
                  holdout_mean_severity=float(test.mean()),
                  fitted_mean_severity=float(np.exp(fitted.mu + fitted.sig**2 / 2)),
                  holdout_ln_mean_logscore=float(ln_ll.mean()),
                  holdout_gamma_mean_logscore=float(ga_ll.mean()),
                  tail_threshold=u, tail_count=len(tail), tail_pareto_alpha=tail_alpha,
                  tail_warning="95% threshold diagnostic only; small tail sample, not full-severity Pareto fit",
                  model_choice="Lognormal used for demonstration; generated truth is lognormal, so model-recovery is not external validation")
    return fitted, report, train_counts, train, years, losses, cut


def parameter_draws(path, count=40, seed=77, template=Portfolio(n=5000)):
    """Block bootstrap exposure years; preserve count-severity association.
    Parameter-only draws; subsequent simulated metrics include inner MC noise.
    """
    _, _, _, _, years, losses, cut = study(path, template)
    rng = np.random.default_rng(seed)
    blocks = [losses[(years == y) & (losses > 0)] for y in range(1, cut + 1)]
    result = []
    for _ in range(count):
        sampled = [blocks[i] for i in rng.integers(0, cut, cut)]
        result.append(fit_log_normal(np.array([len(a) for a in sampled]), np.concatenate(sampled), template))
    return result
