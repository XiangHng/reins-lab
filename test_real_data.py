"""Independent checks for truncation, source semantics and contract replay."""
import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

import real_data as real


@pytest.fixture(scope="module")
def fitted():
    years, x = real.load()
    return x[years <= 1987], real.fit(x[years <= 1987])


def test_pinned_observed_source():
    y, x = real.load()
    assert len(x) == 2167 and sum(y <= 1987) == 1504 and sum(y > 1987) == 663
    assert x[0] == pytest.approx(1.683748) and max(x) == pytest.approx(263.2504, rel=1e-4)
    rows = list(csv.DictReader((real.ROOT/"data/danish_fire.csv").open()))
    assert rows[0]["date"] == "1980-01-03" and rows[-1]["date"] == "1990-12-31"
    assert len({r['date'] for r in rows}) < len(rows), "same-day rows must survive conversion"
    from tools.prepare_danish import RAW_SHA
    assert hashlib.sha256((real.ROOT/"data/raw/danishuni.rda").read_bytes()).hexdigest() == RAW_SHA


@pytest.mark.parametrize("value", ["nan", "inf", "0.99", "-1"])
def test_ingestion_rejects_invalid_recorded_losses(tmp_path, value):
    path = tmp_path/"bad.csv"
    path.write_text("source_row,date,loss_m_dkk_1985\n1,1980-01-03,"+value+"\n")
    with pytest.raises(ValueError, match="finite losses"):
        real.load(path)


def test_ingestion_rejects_duplicate_identity(tmp_path):
    path = tmp_path/"bad.csv"
    path.write_text("source_row,date,loss_m_dkk_1985\n1,1980-01-03,2\n1,1980-01-03,3\n")
    with pytest.raises(ValueError, match="source rows"):
        real.load(path)


def test_truncated_density_normalizes(fitted):
    _, p = fitted
    ln = stats.lognorm(p['sigma'], scale=np.exp(p['mu']))
    total, _ = integrate.quad(lambda x: ln.pdf(x)/ln.sf(1), 1, np.inf)
    assert total == pytest.approx(1, abs=1e-6)
    # At least half the unconditioned distribution is below the observation
    # threshold; a naive untruncated likelihood is materially different.
    assert ln.cdf(1) > .5


def test_conditional_quantiles(fitted):
    train, p = fitted
    u = np.array([.001, .2, .5, .95, .999])
    x = real.severity_ppf(u, "Truncated lognormal", train, p)
    ln = stats.lognorm(p['sigma'], scale=np.exp(p['mu']))
    assert np.allclose((ln.cdf(x)-ln.cdf(1))/ln.sf(1), u)
    assert np.all(x >= 1) and np.all(np.diff(x) > 0)


def test_splice_mass_and_tail_quantile(fitted):
    train, p = fitted
    w = p['tail_weight']
    u = np.array([.001, 1-w-1e-8, 1-w+w*.5])
    x = real.severity_ppf(u, "Empirical + GPD", train, p)
    assert 1 <= x[0] <= x[1] <= p['threshold'] < x[2]
    assert stats.genpareto.cdf(x[2]-p['threshold'], p['xi'], scale=p['beta']) == pytest.approx(.5)


def test_holdout_never_enters_training_fit(fitted):
    train, p = fitted
    years, x = real.load()
    modified = x.copy()
    modified[years > 1987] *= 100
    assert real.fit(modified[years <= 1987]) == p
    assert real.scores(train, modified[years > 1987], p)['pareto'] < real.scores(train, x[years > 1987], p)['pareto']


def test_gpd_support_failure_is_visible(fitted):
    train, p = fitted
    p = dict(p, xi=-.5, beta=1, threshold=8)
    score = real.scores(train, np.array([100.]), p)
    assert score['gpd_tail'] is None and score['gpd_support_failures'] == 1


def test_historical_replay_hand_calculation():
    # Two claims: 10 and 25, pay 5 each for 5 xs 5, exhaust annual 10.
    r = real.replay(np.array([1987, 1987, 1988]), np.array([10., 25., 1.]), [real.CONTRACTS[1]])
    assert r[0]['gross'] == 35 and r[0]['recovery'] == 10 and r[0]['net'] == 25
    assert r[1]['recovery'] == 0 and r[1]['net'] == 1


def test_shared_simulated_years_and_cap_bounds(fitted):
    train, p = fitted
    rows, config = real.simulate_models(np.array([170, 200, 180, 210, 160, 195, 175, 214]), train, p, n=1001)
    for model in {r['model'] for r in rows}:
        group = [r for r in rows if r['model'] == model]
        assert len({r['mean_gross'] for r in group}) == 1
        assert len({r['gross_tvar99'] for r in group}) == 1
        for r in group:
            cap = r['annual_recovery_cap']
            assert r['mean_gross']-r['mean_net'] == pytest.approx(r['expected_recovery'])
            assert -1e-8 <= r['tail_reduction'] <= cap+1e-8
            assert 0 <= r['exhaustion_probability'] <= 1
            assert r['paired_mc_lower'] <= r['paired_mc_upper']
    assert config['n'] == 1001
