from dataclasses import replace
import numpy as np
import pytest
from engine import Portfolio, SCEN, TREATIES, grid, robust, stat
from analytics import tvar, paired_bootstrap, rank_probability, choose, frontier
from calibration import generate, study, read_experience, parameter_draws


@pytest.fixture(scope='module')
def g(): return grid(Portfolio(n=3000))


def test_partition_tvar_matches_sorted_fractional():
    rng=np.random.default_rng(1)
    for n in [3,101,1000]:
        a=rng.normal(size=n)
        for alpha in [.9,.99,.995]:
            assert tvar(a,alpha)==pytest.approx(stat(a,alpha)['tv'])


def test_pair_identical_is_zero(g):
    r=g['Base','C']; b=paired_bootstrap(r,r,draws=30)
    assert b['net_tvar_difference']['se']==0
    assert b['runoff_value_difference']['estimate']==0


def test_paired_direction_and_sign(g):
    a,b=g['Base','A'],g['Base','B']
    result=paired_bootstrap(a,b,draws=80)
    assert result['net_tvar_difference']['lower']>0
    assert result['net_tvar_difference']['se']<1


def test_rank_shares_sum(g):
    assert sum(rank_probability(g,b=20).values())==pytest.approx(1)


def test_no_cover_candidate_and_infeasibility(g):
    unconstrained=choose(g,budget=1000,tail_limit=1e6)
    assert 'None' in [r['treaty'] for r in unconstrained['options']]
    impossible=choose(g,budget=0,tail_limit=0)
    assert impossible['winner'] is None
    zero_budget=choose(g,budget=0,tail_limit=1e6)
    assert zero_budget['winner']=='None'


def test_frontier_dominance():
    rows=[dict(treaty='a',max_premium=10,max_tail=100),dict(treaty='b',max_premium=12,max_tail=110),
          dict(treaty='c',max_premium=15,max_tail=80)]
    assert [r['treaty'] for r in frontier(rows)]==['a','c']


def test_mc_cushion_can_reject_point_feasible_option():
    g={(SCEN[0].name,TREATIES[0].name):dict(value=1,prem=1,tvN=10,tail_se=1)}
    assert choose(g,SCEN[:1],TREATIES[:1],budget=2,tail_limit=11)['winner']=='None'
    assert choose(g,SCEN[:1],TREATIES[:1],budget=2,tail_limit=11,mc_buffer=2)['winner'] is None


def test_synthetic_calibration_pipeline(tmp_path):
    path=tmp_path/'experience.csv'; generate(path)
    fitted,report,*_=study(path)
    assert report['training_years']==30 and report['holdout_years']==10
    assert fitted.lam>0 and fitted.sig>0
    assert report['holdout_ln_mean_logscore']>report['holdout_gamma_mean_logscore']
    draws=parameter_draws(path,count=3)
    assert len(draws)==3 and len({r.mu for r in draws})>1


def test_duplicate_experience_rejected(tmp_path):
    path=tmp_path/'bad.csv'
    path.write_text('year,occurrence_id,ultimate_loss_m,source\n1,a,2,SYNTHETIC\n1,a,3,SYNTHETIC\n')
    with pytest.raises(ValueError): read_experience(path)


def test_paired_delay_guard(g):
    with pytest.raises(ValueError): paired_bootstrap(g['Recovery stress','A'],g['Recovery stress','B'])
