"""Check provenance, exported economics, local links and representative reruns."""
import csv
import hashlib
import json
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit, unquote
import numpy as np
from engine import Portfolio, Scenario, Treaty, Pricing, PAT, simulate, quote, evaluate

ROOT=Path(__file__).resolve().parent


class Links(HTMLParser):
    def __init__(self): super().__init__(); self.links=[]
    def handle_starttag(self,tag,attrs):
        for key,value in attrs:
            if key in ('href','src') and value: self.links.append(value)


def validate():
    d=json.loads((ROOT/'data/results.json').read_text(encoding='utf-8'))
    manifest=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
    for group in ('inputs','outputs'):
        for name,expected in manifest[group].items():
            actual=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            assert actual==expected,f'Stale {group} artefact: {name}; run python build.py'
    js=(ROOT/'assets/results.js').read_text(encoding='utf-8')
    assert json.loads(js.removeprefix('window.REINS_DATA = ').strip().removesuffix(';'))==d
    csvrows=list(csv.DictReader((ROOT/'results.csv').open(encoding='utf-8',newline='')))
    assert len(csvrows)==len(d['rows'])==len(d['scenarios'])*len(d['treaties'])
    for r,c in zip(d['rows'],csvrows):
        assert r['scenario']==c['scenario'] and r['treaty']==c['treaty']
        for key,value in r.items():
            if isinstance(value,(int,float)):
                assert np.isclose(value,float(c[key])),f'CSV mismatch {key}'
        cash=r['xl_upfront']+r['aggregate_premium']+r['expected_reinstatement']+r['qs_gross_premium']-r['ceding_commission']
        assert np.isclose(cash,r['premium'])
        assert np.isclose(r['premium']-r['recovery_pv'],r['expected_cost'])
        assert np.isclose(.1*r['capital_annuity']-r['expected_cost'],r['runoff_value_10pct'])
        assert np.isclose(r['gross_mean_pv']-r['recovery_pv'],r['net_mean_pv'])
        assert r['net_tvar_se']>=0
        if r['treaty']=='None':
            assert abs(r['runoff_value_10pct'])<1e-9 and r['premium']==0
    for page in ('index.html','synthetic.html','app.html','report.html'):
        parser=Links(); parser.feed((ROOT/page).read_text(encoding='utf-8'))
        for link in parser.links:
            parsed=urlsplit(link)
            if parsed.scheme or parsed.netloc or not parsed.path: continue
            target=(ROOT/unquote(parsed.path)).resolve()
            assert target.is_relative_to(ROOT) and target.exists(),f'Broken local link: {page} -> {link}'
    p=Portfolio(**d['portfolio']); samples={}
    for scale in {s['freq_scale'] for s in d['scenarios']}: samples[scale]=simulate(p,scale)
    pricing=Pricing(**d['pricing'])
    for name in ('None','A','B','C','QS only'):
        tr=next(Treaty(**t) for t in d['treaties'] if t['name']==name)
        q=quote(samples[1],tr,p,pricing)
        for scenario in ('Base','Recovery stress'):
            sc=next(Scenario(**s) for s in d['scenarios'] if s['name']==scenario)
            r=evaluate(samples[sc.freq_scale],sc,tr,p,fixed_quote=q)
            exported=next(a for a in d['rows'] if a['scenario']==scenario and a['treaty']==name)
            assert np.isclose(r['tvN'],exported['net_tvar_pv'],rtol=1e-12)
            assert np.isclose(r['value'],exported['runoff_value_10pct'],rtol=1e-12,atol=1e-10)
    print(f'PASS: source/output SHA-256, {len(csvrows)} rows, CSV/JSON/JS parity, cash/economic identities, local links, 10 representative reruns')


if __name__=='__main__': validate()
