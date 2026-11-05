"""Paired uncertainty, constrained decisions, fixed-price sensitivities."""
from dataclasses import replace
import numpy as np
from engine import Portfolio, Pricing, SCEN, TREATIES, simulate, quote, evaluate, grid, robust, stat


def tvar(a, alpha=.99):
    a = np.asarray(a, dtype=float)
    if a.ndim != 1 or len(a) < 2 or not 0 < alpha < 1 or np.any(~np.isfinite(a)):
        raise ValueError("invalid TVaR input")
    mass = (1-alpha)*len(a)
    whole = int(np.floor(mass + 1e-10))
    frac = max(0., mass-whole)
    k = max(0, len(a)-whole-1)
    s = np.partition(a, k)
    total = s[-whole:].sum() if whole else 0.
    if frac > 1e-10:
        total += frac*s[-whole-1]
    return float(total/mass)


def bootstrap_se(a, b=200, seed=0):
    if b < 2:
        raise ValueError("at least two bootstrap draws required")
    rng = np.random.default_rng(seed)
    return float(np.std([tvar(a[rng.integers(0,len(a),len(a))]) for _ in range(b)], ddof=1))


def interval(draws, estimate):
    return dict(estimate=float(estimate), se=float(np.std(draws, ddof=1)),
                lower=float(np.quantile(draws,.025)), upper=float(np.quantile(draws,.975)))


def paired_bootstrap(a, b, draws=300, seed=13, coc=.10):
    """Base no-delay only. Shared year resample; quoted upfront premiums fixed,
    variable reinstatement expense resampled. All-in price uncertainty omitted.
    Differences reported as first minus second, NOT TVaR(first-second).
    """
    if draws < 2 or len(a['G']) != len(b['G']) or a['capital_alpha'] != b['capital_alpha']:
        raise ValueError("incompatible paired results")
    for r in (a,b):
        if not np.isclose(r['v'],r['recovery_v']):
            raise ValueError("paired economic bootstrap currently requires no recovery delay")
    # No-delay common payout implies deterministic homogeneous capital scaling.
    # Recover common deterministic capital-cost scaling from gross runoff.
    den = a['capital_g'][0]
    factor = float(a['capital_g'] @ a['capital_charge_weights'] / den) if den else 0
    if not np.isclose(a['v'],b['v']) or not np.array_equal(a['capital_charge_weights'],b['capital_charge_weights']):
        raise ValueError("paired results require identical discount/runoff assumptions")
    if not np.array_equal(a['G'],b['G']):
        raise ValueError("paired results must share identical gross simulation years")
    rng = np.random.default_rng(seed)
    tv, values = [], []
    for _ in range(draws):
        ix = rng.integers(0,len(a['G']),len(a['G']))
        tv.append(tvar(a['net_pv'][ix])-tvar(b['net_pv'][ix]))
        vals=[]
        for r in (a,b):
            gross=r['G'][ix]*r['v']; net=r['net_pv'][ix]
            relief=tvar(gross,r['capital_alpha'])-gross.mean()-tvar(net,r['capital_alpha'])+net.mean()
            vals.append(coc*factor*relief-r['expense_by_year'][ix].mean())
        values.append(vals[0]-vals[1])
    return dict(net_tvar_difference=interval(tv,a['tvN']-b['tvN']),
                runoff_value_difference=interval(values,coc*(a['capital_annuity']-b['capital_annuity'])-a['exp_cost']+b['exp_cost']),
                conditioning="Fixed parameters and Base indications; paired simulated years; excludes parameter/model/market-price uncertainty")


def breakeven_coc(r):
    return r['breakeven_coc']


def rank_probability(g, scen=SCEN[:4], trs=TREATIES, b=160, seed=0):
    if b < 1:
        raise ValueError("positive bootstrap draw count required")
    eligible=[t for t in trs if g[scen[0].name,t.name]['prem']>0]
    if not eligible:
        raise ValueError("no positive-premium structures")
    rng=np.random.default_rng(seed); n=len(g[scen[0].name,eligible[0].name]['G'])
    wins={t.name:0 for t in eligible}
    for _ in range(b):
        ix=rng.integers(0,n,n)
        worst={t.name:min((tvar(g[s.name,t.name]['G'][ix]*g[s.name,t.name]['v'])-
                  tvar(g[s.name,t.name]['net_pv'][ix]))/g[s.name,t.name]['prem'] for s in scen) for t in eligible}
        best=max(worst.values()); tied=[name for name,v in worst.items() if np.isclose(v,best,rtol=1e-12,atol=1e-12)]
        for name in tied:
            wins[name]+=1/len(tied)
    return {k:v/b for k,v in wins.items()}


def choose(g, scenarios=SCEN, treaties=TREATIES, budget=35, tail_limit=235, mc_buffer=0):
    """Example risk appetite, not an estimated insurer mandate. Enforce EVERY
    stress scenario's expected cash premium and net TVaR99 PV before maximin value.
    """
    if not np.isfinite(budget) or not np.isfinite(tail_limit) or min(budget,tail_limit)<0 or not np.isfinite(mc_buffer) or mc_buffer<0:
        raise ValueError("budget/tail limit must be finite/nonnegative")
    options=[]
    for t in treaties:
        rows=[g[s.name,t.name] for s in scenarios]
        if mc_buffer and any('tail_se' not in r for r in rows):
            raise ValueError("MC buffer requires tail_se for each result")
        options.append(dict(treaty=t.name, worst_value=min(r['value'] for r in rows),
                            max_premium=max(r['prem'] for r in rows), max_tail=max(r['tvN'] for r in rows),
                            buffered_tail=max(r['tvN']+mc_buffer*r.get('tail_se',0) for r in rows)))
    feasible=[r for r in options if r['max_premium']<=budget and r['buffered_tail']<=tail_limit]
    winner=max(feasible,key=lambda r:r['worst_value'])['treaty'] if feasible else None
    return dict(winner=winner,budget=budget,tail_limit=tail_limit,mc_buffer=mc_buffer,options=options,
                status="feasible" if feasible else "No feasible structure; renegotiate or revise appetite explicitly")


def frontier(rows):
    """Pareto efficiency: lower cash premium AND lower PV tail. No cover included."""
    return [a for a in rows if not any(b['max_premium']<=a['max_premium'] and b['max_tail']<=a['max_tail']
              and (b['max_premium']<a['max_premium'] or b['max_tail']<a['max_tail']) for b in rows)]


def sensitivities(p, cl, treaties=TREATIES):
    fixed={t.name:quote(cl,t,p) for t in treaties}
    cases=[('Severity -20%',replace(SCEN[0],severity_scale=.8)),
           ('Severity +20%',replace(SCEN[0],severity_scale=1.2)),
           ('Recovery haircut 20%',replace(SCEN[0],recovery_haircut=.2)),
           ('Recovery delay 2y',replace(SCEN[0],payment_delay=2))]
    result=[]
    for label,sc in cases:
        for t in treaties:
            r=evaluate(cl,sc,t,p,fixed_quote=fixed[t.name])
            result.append(dict(case=label,treaty=t.name,value=r['value'],tail=r['tvN'],premium=r['prem']))
    for label,comm in [('QS commission 0%',0),('QS commission 40%',.4)]:
        for t in treaties:
            q=replace(fixed[t.name],commission=fixed[t.name].qs_gross*comm)
            r=evaluate(cl,SCEN[0],t,p,fixed_quote=q)
            result.append(dict(case=label,treaty=t.name,value=r['value'],tail=r['tvN'],premium=r['prem']))
    for label,scale in [('Upfront XL/Agg quote +25%',1.25),('Upfront XL/Agg quote -15%',.85)]:
        for t in treaties:
            q=replace(fixed[t.name],xl_upfront=fixed[t.name].xl_upfront*scale,aggregate=fixed[t.name].aggregate*scale)
            r=evaluate(cl,SCEN[0],t,p,fixed_quote=q)
            result.append(dict(case=label,treaty=t.name,value=r['value'],tail=r['tvN'],premium=r['prem']))
    return result


if __name__=='__main__':
    from build import build
    build()
