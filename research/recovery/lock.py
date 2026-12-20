"""Freeze the list of models and their byte allocations before revealing either panel."""
from common import *
import sys
tags=['orig','old','freq','impact','adaptive','script','lean','lean_lora']
def snapshot():
    dev={r['tag']:r for r in read('results/dev/summary.csv')}
    assert set(tags)==set(dev)
    def score(t):
        d=dev[t]
        return int(d['lost']),int(not int(d['passes'])),float(d['worst_pct']),float(d['delta_pct'])
    best=min(tags[1:],key=score)
    files=['PROTOCOL.md','prepare.py','score_model.cpp','model.hpp','fit.py','build.py','results/impact.csv','results/dev/summary.csv','results/dev/details.csv']
    files.extend('recipes/'+t+'.json' for t in tags[2:])
    files.extend(g+'/'+n+'.tsv' for g in ['blind1','blind2'] for n in ('prompts','gold','texts'))
    files.extend('synthetic/'+t+'.tsv' for t in ('train','train_chat','dev'))
    return dict(tags=tags,primary=best,selection='development answer losses, screen failure, worst group delta, pooled delta in that order',files={p:digest(p) for p in files})
if __name__=='__main__':
    p=Path('results/frozen.json')
    cfg=snapshot()
    if '--freeze' in sys.argv:
        if p.exists():raise FileExistsError('Use a separate output tree for a new study')
        p.write_text(json.dumps(cfg,indent=2)+'\n')
    assert cfg==json.loads(p.read_text())
    print('Primary:',cfg['primary'],'lock SHA256',digest(p),flush=True)
