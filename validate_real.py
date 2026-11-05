"""Offline evidence validation, with independent historical payment arithmetic."""
import csv
import json
from html.parser import HTMLParser
from urllib.parse import urlsplit, unquote
import numpy as np
import real_data as real


def validate():
    root = real.ROOT
    d = json.loads((root/'data/real_results.json').read_text(encoding='utf-8'))
    manifest = json.loads((root/'data/real_manifest.json').read_text(encoding='utf-8'))
    for group in manifest.values():
        for path, expected in group.items():
            assert real.sha(root/path) == expected, f'Stale real artifact: {path}; run python real_data.py'
    for path, expected in d['source']['sha256'].items():
        assert real.sha(root/path) == expected, f'Source modified: {path}'
    js = (root/'assets/real_results.js').read_text(encoding='utf-8')
    assert json.loads(js.removeprefix('window.REAL_DATA = ').strip().removesuffix(';')) == d
    for name, key in [('data/historical_replay.csv', 'annual'), ('data/real_model_comparison.csv', 'rows')]:
        with (root/name).open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(d[key])
        for exported, row in zip(rows, d[key]):
            for k, v in row.items():
                if isinstance(v, (int, float)):
                    assert np.isclose(float(exported[k]), v, rtol=1e-12, atol=1e-10)
                else:
                    assert exported[k] == v
    years, losses = real.load()
    assert d['training']['end'] < d['holdout']['start']
    assert d['training']['n']+d['holdout']['n'] == len(losses) == 2167
    # Deliberately independent of engine.recoveries and real.replay.
    for c in d['contracts']:
        for year in range(1980, 1991):
            observed = losses[years == year]
            gross = sum(observed)
            recovery = min(sum(min(max(float(x)-c['ret'], 0), c['lim']) for x in observed), c['lim']*(1+c['rn']))
            r = next(r for r in d['annual'] if r['year'] == year and r['treaty'] == c['name'])
            assert np.isclose(r['gross'], gross)
            assert np.isclose(r['recovery'], recovery)
            assert np.isclose(r['net'], gross-recovery)
    for r in d['rows']:
        assert np.isclose(r['mean_gross']-r['mean_net'], r['expected_recovery'])
        assert np.isclose(r['gross_tvar99']-r['net_tvar99'], r['tail_reduction'])
        assert -1e-8 <= r['tail_reduction'] <= r['annual_recovery_cap']+1e-8
    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for k, v in attrs:
                if k not in ('href', 'src') or not v:
                    continue
                link = urlsplit(v)
                if link.scheme or link.netloc or not link.path:
                    continue
                target = (root/unquote(link.path)).resolve()
                assert target.is_relative_to(root) and target.exists(), f'Broken local link: {v}'
    Links().feed((root/'index.html').read_text(encoding='utf-8'))
    print(f"PASS: real source/output hashes, JS/CSV parity, {len(d['annual'])} independent historical payments, {len(d['rows'])} model/contract rows and homepage links")


if __name__ == '__main__':
    validate()
