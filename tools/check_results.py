"""Check the compact experimental ledger with the Python standard library."""
from collections import Counter
import csv
from pathlib import Path
import math
import sys

ROOT = Path(__file__).resolve().parents[1] / 'results'

def read(name):
    with (ROOT / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert rows and all(None not in r and None not in r.values() for r in rows)
    return rows

def main():
    sizes = [int(x['bytes']) for x in read('storage')]
    base, gguf, e2c, e2m, eng = sizes
    assert base > gguf > e2c > e2m > eng
    assert base - gguf == 313_944_224 - 78_236_224
    assert e2m - eng == (1_300_862_816 - 680_885_392
                         + 214_412_347 - 141_373 * 864 - 64 - 262_144 - 32_768)
    print(f'E2M {e2m:,} bytes, {100*(1-e2m/base):.3f}% smaller than input')
    print(f'E2EN {eng:,} bytes, {100*(1-eng/base):.3f}% smaller than input')
    policies = read('english')
    assert len(policies) == 8
    for p in policies:
        assert abs(e2m - float(p['extra_mb_rounded'])*1e6 - float(p['estimated_gb'])*1e9) <= 55000
        for g, n in [('english',23389),('accent',321),('nonlatin',310),('code',319),('math',326)]:
            assert 0 <= int(p[g+'_tokens']) <= n
            assert 0 <= int(p[g+'_intact']) <= (1000 if g=='english' else 20)
        print(f"{p['policy']:12s} {100*int(p['english_tokens'])/23389:7.3f}% English tokens, {p['english_intact']}/1000 intact")
    arms = ['reference','target128','target1024','energy_control','random_control']
    groups = ['zh','translate','copy','ar']
    prompts = read('chat')
    assert Counter(x['group'] for x in prompts) == Counter({g:5 for g in groups})
    expected = [(3,5,5,5),(5,4,5,5),(2,4,5,5),(3,5,5,5),(3,5,5,5)]
    for arm, want in zip(arms,expected):
        hits = Counter()
        for item in prompts:
            val = item[arm].strip()
            if item['group'] != 'copy':
                val = val.rstrip('.。!?！？，،؟').strip()
            if val in item['accepted'].split('|'):
                hits[item['group']] += 1
        assert tuple(hits[g] for g in groups) == want, (arm,hits)
    table = read('neurons')
    diffs = {'reference':0.0}
    for arm in arms[1:]:
        rows = {r['panel']:r for r in table if r['mask']==arm}
        assert len(rows)==10 and sum(int(r['positions']) for r in rows.values())==1583
        delta = {k: math.log1p(float(r['ppl_change_pct'])/100) for k,r in rows.items()}
        diffs[arm] = delta['zh'] - sum(delta[k] for k in ('ja','en','ar','fr','ko'))/5
        for r in rows.values():
            assert float(r['ppl_lo']) <= float(r['ppl_change_pct']) <= float(r['ppl_hi'])
            assert 0 <= int(r['top_flips']) <= int(r['positions'])
    for c in read('contrasts'):
        value = diffs[c['target']] - diffs[c['control']]
        assert abs(value-float(c['delta_nll_contrast_nats'])) < 2e-5
        assert float(c['ci_lo']) <= value <= float(c['ci_hi'])
    assert len(read('context'))==3
    print('Passed storage, coverage, 100 answers and paired effect checks.')

if __name__=='__main__':
    if not __debug__:
        sys.exit('Enable assertions to run the checks.')
    main()
