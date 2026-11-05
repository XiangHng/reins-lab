"""Rebuild authoritative offline artefacts from one Python model."""
import csv
import hashlib
import html
import json
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from engine import VERSION, Portfolio, Pricing, SCEN, TREATIES, Treaty, simulate, quote, evaluate, grid, robust
from analytics import bootstrap_se, paired_bootstrap, rank_probability, choose, frontier, sensitivities
from calibration import generate, study, parameter_draws

ROOT=Path(__file__).resolve().parent


def save_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def clean(obj):
    if isinstance(obj,np.ndarray): return clean(obj.tolist())
    if isinstance(obj,(np.floating,np.integer)): return clean(obj.item())
    if isinstance(obj,float) and not np.isfinite(obj): raise ValueError('nonfinite export')
    if isinstance(obj,dict): return {str(k):clean(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)): return [clean(v) for v in obj]
    return obj


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def row(sc,tr,r,se):
    q=r['quote']
    return dict(scenario=sc.name,treaty=tr.name,gross_tvar_pv=r['sg']['tv']*r['v'],
                net_tvar_pv=r['tvN'],net_tvar_se=se,net_var995_pv=r['var995_net'],
                gross_mean_pv=r['sg']['m']*r['v'],net_mean_pv=float(r['net_pv'].mean()),
                premium=r['prem'],xl_upfront=q.xl_upfront,aggregate_premium=q.aggregate,
                expected_reinstatement=r['reinstatement'],qs_gross_premium=q.qs_gross,
                ceding_commission=q.commission,recovery_pv=float(r['C'].mean())*r['recovery_v'],
                capital_proxy_t0=r['relief'],capital_annuity=r['capital_annuity'],
                expected_cost=r['exp_cost'],runoff_value_10pct=r['value'],
                single_year_value_10pct=r['single_year_value'],breakeven_coc=r['breakeven_coc'],
                efficiency=r['eff'],net_loss_ratio=r['nlr'],net_earned_premium=r['net_earned'],
                affordable_premium_10pct=r['max_affordable_premium'],
                quote_headroom_10pct=r['quote_headroom'])


def build():
    (ROOT/'data').mkdir(exist_ok=True); (ROOT/'assets').mkdir(exist_ok=True)
    experience=ROOT/'data'/'synthetic_experience.csv'
    generate(experience)
    p,calibration,*_=study(experience,Portfolio(n=100000))
    print('1/7: calibrated SYNTHETIC experience; main simulation 100,000 years',flush=True)
    g=grid(p); cl=simulate(p)
    rows=[]; curves={}; runoff={}
    for sc in SCEN:
        for tr in TREATIES:
            r=g[sc.name,tr.name]
            se=bootstrap_se(r['net_pv'],b=160,seed=19)
            r['tail_se']=se
            rows.append(row(sc,tr,r,se))
            probs=np.geomspace(.0001,1,85)
            curves[f'{sc.name}|{tr.name}']=dict(probability=probs.tolist(),
                gross=np.quantile(r['G']*r['v'],1-probs).tolist(),
                net=np.quantile(r['net_pv'],1-probs).tolist())
            runoff[f'{sc.name}|{tr.name}']=dict(gross=r['capital_g'].tolist(),net=r['capital_n'].tolist(),
                relief=r['annual_relief'].tolist(),weights=r['capital_charge_weights'].tolist())
    print('2/7: paired confidence intervals and conditional rank stability',flush=True)
    paired={f'{a} minus {b}':paired_bootstrap(g['Base',a],g['Base',b],draws=240)
            for a,b in [('A','B'),('C','None'),('C','QS only')]}
    ranks=rank_probability(g,b=160)
    decision=choose(g,tail_limit=235,mc_buffer=2)
    print('3/7: fixed-quote stress and multi-seed convergence',flush=True)
    sensitivity=sensitivities(p,cl)
    convergence=[]
    tr=TREATIES[3]; fixed=g['Base','C']['quote']
    for n in [10000,50000,100000]:
        for seed in [11,29,83]:
            pp=replace(p,n=n,seed=seed)
            rr=evaluate(simulate(pp),SCEN[0],tr,pp,fixed_quote=fixed)
            convergence.append(dict(n=n,seed=seed,tail=rr['tvN'],value=rr['value']))
    print('4/7: parameter bootstrap with fixed indications; separate from MC intervals',flush=True)
    bands={t.name:[] for t in TREATIES}
    for pp in parameter_draws(experience,count=40,template=replace(p,n=10000,seed=811)):
        cc=simulate(pp)
        for tr in TREATIES:
            rr=evaluate(cc,SCEN[0],tr,pp,fixed_quote=g['Base',tr.name]['quote'])
            bands[tr.name].append((rr['tvN'],rr['value']))
    parameter_bands={name:dict(tail_lower=float(np.quantile(a,.025,axis=0)[0]),
        tail_upper=float(np.quantile(a,.975,axis=0)[0]),value_lower=float(np.quantile(a,.025,axis=0)[1]),
        value_upper=float(np.quantile(a,.975,axis=0)[1])) for name,a in bands.items()}
    print('5/7: distribution and capital/payout-model challenge',flush=True)
    model_risk=[]
    mean=np.exp(p.mu+p.sig**2/2)
    for label,pp in [('Lognormal sigma +0.2',replace(p,sig=p.sig+.2)),
                     ('Capped Pareto alpha 2.2, uncapped-mean matched',replace(p,sev='pa',alp=2.2,xm=mean*1.2/2.2))]:
        cc=simulate(pp)
        for tr in TREATIES:
            rr=evaluate(cc,SCEN[0],tr,pp,fixed_quote=g['Base',tr.name]['quote'])
            model_risk.append(dict(case=label,treaty=tr.name,tail=rr['tvN'],value=rr['value']))
    for label,pattern,alpha in [('Longer tail 25/25/20/15/10/5%',np.array([.25,.25,.20,.15,.10,.05]),.995),
                               ('Capital TVaR99 instead of 99.5',np.array([.45,.30,.15,.10]),.99)]:
        for tr in TREATIES:
            rr=evaluate(cl,SCEN[0],tr,p,fixed_quote=g['Base',tr.name]['quote'],pattern=pattern,capital_alpha=alpha)
            model_risk.append(dict(case=label,treaty=tr.name,tail=rr['tvN'],value=rr['value']))
    print('6/7: exploratory treaty design grid (screening, not certified optimization)',flush=True)
    designs=[]; ps=replace(p,n=10000); ccs=simulate(ps); candidates=[]
    for ret in [3,5,8,12]:
        for lim in [10,15,25]:
            for qs in [0,25]: candidates.append(Treaty(f'R{ret}/L{lim}/QS{qs}',qs=qs,ret=ret,lim=lim,rn=1))
    gg=grid(ps,trs=candidates)
    for t in candidates:
        rr=[gg[s.name,t.name] for s in SCEN]
        designs.append(dict(treaty=t.name,max_premium=max(r['prem'] for r in rr),
            max_tail=max(r['tvN'] for r in rr),worst_value=min(r['value'] for r in rr)))
    screen=sorted([d for d in designs if d['max_premium']<=35 and d['max_tail']<=220],key=lambda d:d['worst_value'],reverse=True)
    # Independent larger-sample check of the screened winner; upfront indications
    # held at their screening values to avoid disguising selection error as repricing.
    design_check=None
    if screen:
        winner=next(t for t in candidates if t.name==screen[0]['treaty'])
        pscheck=replace(p,n=100000,seed=919); cq=quote(ccs,winner,ps)
        checked=[evaluate(simulate(pscheck,s.freq_scale),s,winner,pscheck,fixed_quote=cq) for s in SCEN]
        design_check=dict(treaty=winner.name,seed=919,n=100000,
                          worst_value=min(r['value'] for r in checked),max_tail=max(r['tvN'] for r in checked),
                          max_premium=max(r['prem'] for r in checked),
                          tail_limit=220,budget=35,
                          feasible=max(r['tvN'] for r in checked)<=220 and max(r['prem'] for r in checked)<=35)
    print('7/7: export single-source dashboard, memo and provenance',flush=True)
    payload=dict(version=VERSION,portfolio=asdict(p),pricing=asdict(Pricing()),
        scenarios=[asdict(s) for s in SCEN],treaties=[asdict(t) for t in TREATIES],rows=rows,
        curves=curves,runoff=runoff,paired=paired,ranks=ranks,calibration=calibration,
        decision=decision,frontier=frontier(decision['options']),sensitivity=sensitivity,
        convergence=convergence,parameter_bands=parameter_bands,model_risk=model_risk,
        design_grid=designs,design_check=design_check,
        assumptions=dict(currency='fictional currency millions',data='synthetic',
            capital='TVaR99.5 minus mean of remaining ultimate-loss PV; not one-year own-funds SCR',
            charge_timing='Capital at start of each year; CoC charge paid at year end',
            rip_timing='Amount-only reinstatement premium treated as inception expense; timing approximation',
            parameter_interval='40 exposure-year block bootstrap draws, 10000 inner years each; fixed indications; includes inner MC noise',
            rank_conditioning='160 resamples, fixed parameters and expected premiums; four macro scenarios only; excludes model/market-price risk',
            payout='Deterministic 45/30/15/10 percent in years 1..4; no stochastic reserve development',
            commission='25% illustrative, not market calibrated',
            stress='Six hand-set stresses; no probabilities, no claim of exhaustive robustness'))
    payload=clean(payload)
    (ROOT/'data'/'results.json').write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    (ROOT/'assets'/'results.js').write_text('window.REINS_DATA = '+json.dumps(payload,allow_nan=False)+';\n',encoding='utf-8')
    save_csv(ROOT/'results.csv',rows)
    save_csv(ROOT/'data'/'convergence.csv',convergence)
    save_csv(ROOT/'data'/'sensitivities.csv',sensitivity+model_risk)
    save_csv(ROOT/'data'/'design_grid.csv',designs)
    generate_memo(payload)
    inputs=['engine.py','analytics.py','calibration.py','build.py','data/synthetic_experience.csv']
    outputs=['data/results.json','assets/results.js','results.csv','data/convergence.csv','data/sensitivities.csv','data/design_grid.csv','report.html']
    manifest=dict(version=VERSION,n=p.n,seed=p.seed,
        inputs={name:digest(ROOT/name) for name in inputs},outputs={name:digest(ROOT/name) for name in outputs})
    (ROOT/'data'/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Build complete. Economic maximin:',robust(g)[0],'; mandate choice:',decision['winner'],flush=True)


def generate_memo(d):
    rows=d['rows']; base=[r for r in rows if r['scenario']=='Base']
    opts=d['decision']['options']; best=max(opts,key=lambda r:r['worst_value'])
    fmt=lambda x:'n/a' if x is None else f'{x:.2f}'
    table=''.join(f"<tr><td>{html.escape(r['treaty'])}</td><td>{fmt(r['premium'])}</td><td>{fmt(r['net_tvar_pv'])}</td><td>{fmt(r['capital_proxy_t0'])}</td><td>{fmt(r['single_year_value_10pct'])}</td><td>{fmt(r['runoff_value_10pct'])}</td></tr>" for r in base)
    challenge=''.join(f"<tr><td>{html.escape(r['treaty'])}</td><td>{fmt(r['worst_value'])}</td><td>{fmt(r['max_premium'])}</td><td>{fmt(r['max_tail'])}</td><td>{fmt(r['buffered_tail'])}</td></tr>" for r in opts)
    pair=d['paired']['A minus B']['net_tvar_difference']; parameter=d['parameter_bands']['C']
    memo=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Reinsurance decision memorandum</title><link rel="stylesheet" href="assets/style.css"></head><body><main class="memo"><a href="index.html">← Decision dashboard</a><p class="eyebrow">Investment committee briefing · Model v{d['version']} · Synthetic case study</p><h1>Protection is a constraint.<br>Value is a separate decision.</h1>
    <p class="lead">Evaluate treaty economics against self-retention, fixed Base price indications, capital duration and recovery stresses. All monetary values are fictional currency millions.</p>
    <section><h2>Decision and authority</h2><p>The highest worst-case runoff economic value among the five named alternatives is <strong>{html.escape(best['treaty'])}</strong> ({best['worst_value']:.2f}). Under an <em>illustrative</em> expected cash premium budget of 35 and stressed net TVaR99 PV ceiling of 235, the feasible maximin choice is <strong>{html.escape(d['decision']['winner'] or 'none')}</strong>. Feasibility uses point estimate plus 2 Monte Carlo standard errors in each scenario. This is a numerical cushion, not a joint confidence guarantee or a parameter/model-risk buffer. These limits are assumptions, not an insurer mandate.</p><p><strong>No purchase authority is implied.</strong> Obtain firm terms, validate experience/exposure and test the risk appetite with the capital owner before transacting. The unconstrained economic answer and a mandated protection answer can differ.</p></section>
    <section><h2>Base economics at 10% CoC</h2><div class="tablewrap"><table><thead><tr><th>Structure</th><th>Cash premium</th><th>Net TVaR99 PV</th><th>Initial capital proxy relief</th><th>One-year value</th><th>Runoff value</th></tr></thead><tbody>{table}</tbody></table></div><p>Runoff value = 10% × discounted annual capital-proxy relief − (expected all-in premium − PV collectible recoveries). Returning capital principal is not counted as profit. The one-year column exposes the effect of capital duration.</p></section>
    <section><h2>Stress mandate and price discipline</h2><div class="tablewrap"><table><thead><tr><th>Structure</th><th>Worst runoff value</th><th>Maximum premium</th><th>Maximum net tail</th><th>Tail + 2 SE</th></tr></thead><tbody>{challenge}</tbody></table></div><p>Six stresses include frequency +20% and a combined 10% recovery haircut / one-year recovery delay. Upfront XL, aggregate premium and QS terms are fixed at Base; expected amount-only reinstatement charges can rise. Recovery stress is deterministic, not a calibrated counterparty default model.</p><p>Use the dashboard's maximum affordable premium and quote headroom as negotiation indications. They depend on the selected capital proxy and payout assumption; they are not technical market prices.</p></section>
    <section><h2>What is statistically supported</h2><p>Paired simulated-year bootstrap: A minus B Base net TVaR99 PV = {pair['estimate']:.2f}, 95% percentile interval [{pair['lower']:.2f}, {pair['upper']:.2f}]. This correctly accounts for shared scenarios. Conditional simulation precision does not establish real-world model correctness.</p><p>C's separate synthetic-experience parameter-bootstrap net tail range is [{parameter['tail_lower']:.2f}, {parameter['tail_upper']:.2f}]. The upper end exceeds the illustrative ceiling of 235: the stress/MC-cushion choice is not a parameter-robust approval. This exercise has only 40 parameter draws and includes inner simulation noise. It is neither a market confidence interval nor a combined model-risk bound.</p></section>
    <section><h2>Capital interpretation and material limitations</h2><p>Capital is TVaR99.5 minus mean of remaining ultimate-loss PV, scaled by deterministic payout. It is not Solvency II SCR, a one-year reserve revaluation model, a diversified enterprise capital model or a regulatory risk margin. Assets, ALM, operational risk, tax, stochastic development and counterparty dependence are absent. The <a href="https://www.eiopa.europa.eu/rulebook/solvency-ii-single-rulebook/article-2188_en">SCR definition</a> concerns one-year own-funds VaR99.5, a different quantity.</p><p>Data are generated synthetic occurrences, with a chronological train/holdout study. Success on synthetic data demonstrates model recovery and the workflow, not external applicability. Pricing loadings, commission, payout and macro stresses are illustrative. Longer-tail and distribution challenges are available in the dashboard.</p></section>
    <section><h2>Decision checklist</h2><ol><li>Confirm whether protection is required and approve explicit budget/tail constraints.</li><li>Request firm XL / aggregate / QS quotes with paid reinstatement terms; reconcile ceding commission and event definitions.</li><li>Replace synthetic history with exposure-normalized occurrence experience, including development and claims inflation.</li><li>Have the capital team assess one-year own-funds risk, diversification and actual capital constraints.</li><li>Re-run independent validation and accept model risk before implementation.</li></ol><p><a href="MODEL_CARD.md">Technical model card</a> · <a href="REVIEW.md">Model review</a> · <a href="data/manifest.json">Reproduction manifest</a></p></section></main></body></html>'''
    (ROOT/'report.html').write_text(memo,encoding='utf-8')


if __name__=='__main__': build()
