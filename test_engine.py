from dataclasses import replace
import numpy as np
import pytest
from engine import Portfolio, Scenario, Treaty, Pricing, Quote, PAT, SCEN, TREATIES, simulate, recoveries, quote, evaluate, stat, ns, pv_factor, discount, grid, robust


@pytest.fixture
def hand():
    # Three occurrences of 20 each in year 0, one of 2 in year 1.
    p=Portfolio(n=2,trend=0)
    cl=(np.array([0,0,0,1]),np.array([20.,20.,20.,2.]),np.array([3,1]))
    sc=Scenario('Flat',0,0,0)
    # NS has fixed curvature; use separate explicit discount checks below.
    return p,cl,sc


def test_occurrence_annual_exhaustion_order(hand):
    p,cl,sc=hand
    tr=Treaty('Hand',qs=25,ret=5,lim=10,rn=1,ar=30,al=5)
    r=recoveries(cl,sc,tr,p)
    np.testing.assert_allclose(r['G'],[60,2])
    np.testing.assert_allclose(r['X'],[20,0])
    np.testing.assert_allclose(r['A'],[5,0])
    np.testing.assert_allclose(r['Q'],[8.75,.5])
    np.testing.assert_allclose(r['N'],[26.25,1.5])
    np.testing.assert_allclose(r['reinstated_units'],[1,0])


def test_reinstatement_amount_pro_rata(hand):
    p,_,sc=hand
    cl=(np.array([0,1]),np.array([10.,5.]),np.array([1,1]))
    tr=Treaty('XL',ret=5,lim=10,rn=1)
    q=Quote(tr,8,0,0,0,1)
    r=evaluate(cl,sc,tr,p,fixed_quote=q)
    np.testing.assert_allclose(r['premium_by_year'],[12,8])
    assert r['prem']==10
    assert r['reinstatement']==2


def test_occurrence_is_not_claimant(hand):
    p,_,sc=hand
    tr=Treaty('XL',ret=5,lim=10,rn=0)
    # Two claimants of 4 in same occurrence must be supplied as ONE loss of 8.
    combined=(np.array([0]),np.array([8.]),np.array([1,0]))
    assert recoveries(combined,sc,tr,p)['X'][0]==3


@pytest.mark.parametrize('tr',TREATIES)
@pytest.mark.parametrize('sc',SCEN)
def test_identity_limits_fixed_quote(hand,tr,sc):
    p,cl,_=hand
    r=evaluate(cl,sc,tr,p,fixed_quote=quote(cl,tr,p))
    np.testing.assert_allclose(r['N']+r['C'],r['G'],atol=1e-12)
    assert r['X'].max()<=tr.lim*(1+tr.rn)+1e-12
    assert r['A'].max()<=tr.al+1e-12
    assert r['N'].min()>=-1e-12


def test_quote_solve_allin(hand):
    p,cl,sc=hand; tr=Treaty('XL')
    q=quote(cl,tr,p,base=sc)
    r=evaluate(cl,sc,tr,p,fixed_quote=q)
    x=stat(r['X'])
    assert r['prem']==pytest.approx(1.05*(x['m']+.2*x['sd']))


def test_fixed_quote_not_repriced(hand):
    p,cl,_=hand; tr=TREATIES[3]; q=quote(cl,tr,p)
    lo=evaluate(cl,SCEN[0],tr,p,fixed_quote=q)
    hi=evaluate(cl,replace(SCEN[0],severity_scale=2),tr,p,fixed_quote=q)
    assert hi['quote']==lo['quote']
    assert hi['prem']>=lo['prem'] # only variable reinstatement cash can change


def test_recovery_delay_and_haircut(hand):
    p,cl,_=hand; tr=TREATIES[3]; q=quote(cl,tr,p)
    base=evaluate(cl,SCEN[0],tr,p,fixed_quote=q)
    delay=evaluate(cl,replace(SCEN[0],payment_delay=1),tr,p,fixed_quote=q)
    credit=evaluate(cl,replace(SCEN[0],recovery_haircut=1),tr,p,fixed_quote=q)
    assert delay['tvN']>base['tvN']
    np.testing.assert_allclose(credit['N'],credit['G'])
    assert credit['relief']==pytest.approx(0)


def test_no_cover_economics(hand):
    p,cl,sc=hand
    r=evaluate(cl,sc,TREATIES[0],p)
    assert r['value']==pytest.approx(0,abs=1e-12)
    assert r['prem']==0 and r['breakeven_coc'] is None and r['eff'] is None
    assert r['capital_annuity']==pytest.approx(0,abs=1e-12)


def test_pure_qs_tail_scaling(hand):
    p,cl,sc=hand
    r=evaluate(cl,sc,TREATIES[-1],p)
    np.testing.assert_allclose(r['N'],.75*r['G'])
    assert r['tvN']==pytest.approx(.75*stat(r['G'])['tv']*r['v'])


def test_capital_runoff_and_value_identity(hand):
    p,cl,sc=hand; r=evaluate(cl,sc,TREATIES[3],p)
    assert len(r['capital_n'])==4
    assert r['value']==pytest.approx(.1*r['capital_annuity']-r['exp_cost'])
    assert r['quote_headroom']==pytest.approx(r['value'])
    assert r['capital_annuity']==pytest.approx(r['annual_relief']@discount(np.arange(1,5),sc))
    # No-delay deterministic payout means remaining capital decreases on Base curve.
    rb=evaluate(cl,SCEN[0],TREATIES[3],p)
    assert np.all(np.diff(rb['capital_n'])<=1e-12)


def test_tvar_fractional_boundary():
    assert stat(np.array([1.,2.,3.,4.]),.625)['tv']==pytest.approx((4+.5*3)/1.5)
    assert stat(np.ones(100),.99)['tv']==pytest.approx(1)


def test_discount_zero_and_pattern():
    assert ns(0,SCEN[0])==pytest.approx(.03)
    assert discount(0,SCEN[0])==1
    assert pv_factor(SCEN[0])==pytest.approx(PAT@discount(np.arange(1,5),SCEN[0]))
    with pytest.raises(ValueError): pv_factor(SCEN[0],[.4,.4])


@pytest.mark.parametrize('kwargs',[{'qs':101},{'ret':-1},{'rn':.5},{'lim':np.nan},{'rn':11}])
def test_bad_treaty(kwargs):
    with pytest.raises(ValueError): Treaty('bad',**kwargs)


@pytest.mark.parametrize('kwargs',[{'n':1},{'lam':-1},{'freq':'typo'},{'sig':-1},{'seed':-1},{'mu':np.inf}])
def test_bad_portfolio(kwargs):
    with pytest.raises(ValueError): Portfolio(**kwargs)


@pytest.mark.parametrize('kwargs',[{'recovery_haircut':1.1},{'payment_delay':-1},{'infl':-100}])
def test_bad_scenario(kwargs):
    with pytest.raises(ValueError): Scenario('bad',3,4,1,**kwargs) if 'infl' not in kwargs else Scenario('bad',kwargs['infl'],4,1)


def test_bad_claims_rejected(hand):
    p,cl,sc=hand
    with pytest.raises(ValueError): recoveries((cl[0],cl[1],np.array([2,2])),sc,TREATIES[1],p)
    with pytest.raises(ValueError): recoveries((cl[0],-cl[1],cl[2]),sc,TREATIES[1],p)


def test_quote_terms_must_match(hand):
    p,cl,sc=hand
    with pytest.raises(ValueError): evaluate(cl,sc,TREATIES[2],p,fixed_quote=quote(cl,TREATIES[1],p))


def test_seed_and_zero_event_portfolio():
    p=Portfolio(n=2000)
    a=simulate(p); b=simulate(p)
    for x,y in zip(a,b): np.testing.assert_array_equal(x,y)
    z=simulate(replace(p,lam=0))
    assert z[1].size==0
    r=evaluate(z,SCEN[0],TREATIES[1],replace(p,lam=0))
    assert r['tvN']==0


def test_compound_moments_independent_benchmark():
    p=Portfolio(n=100000,mu=-.8,sig=.7)
    idx,sev,cnt=simulate(p)
    losses=np.bincount(idx,sev,minlength=p.n)
    ex=np.exp(p.mu+p.sig**2/2)
    vx=(np.exp(p.sig**2)-1)*np.exp(2*p.mu+p.sig**2)
    expected_var=p.lam*vx+(p.lam+p.disp*p.lam**2)*ex**2
    assert losses.mean()==pytest.approx(p.lam*ex,rel=.015)
    assert losses.var()==pytest.approx(expected_var,rel=.035)


def test_zero_dispersion_matches_poisson():
    p=Portfolio(n=10000,disp=0)
    np.testing.assert_array_equal(simulate(p)[2],simulate(replace(p,freq='po'))[2])
