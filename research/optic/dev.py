"""Summarize the synthetic developmental screen, separate from end tests."""
from common import *
t=read(ROOT/'results/dev/orig.loss.csv')
byid={r['id']:r for r in read(ROOT/'synthetic/dev.tsv')}
p=[byid[x] for x in json.loads((ROOT/'results/dev/selected.json').read_text())]
out=[]
for path in sorted(Path('results/dev').glob('*.loss.csv')):
    a=read(path)
    assert len(a)==len(t)==827
    assert all(all(x[k]==y[k] for k in ('doc','pos','input','target')) for x,y in zip(a,t))
    o={'tag':path.stem.split('.')[0]}
    for cat in ['all','code','general','math','names']:
        ix=[j for j in range(len(a)) if cat=='all' or p[int(t[j]['doc'])]['category']==cat]
        total=lambda d:sum(float(d[i]['nll']) for i in ix)
        o[cat]=round((total(a)/total(t)-1)*100,5)
    print(o)
    out.append(o)
save(out,'results/dev.csv')
