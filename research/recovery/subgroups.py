"""Diagnostic breakdown of fresh answers. Do not use to choose adapter coefficients."""
from common import *
t=read('specialist/replication/test.tsv')
for r in t:
    r['template']=r['prompt'].split(' ')[0]
    assert r['template'] in ('In','Pronunciation','I','If')
labels=['one','two','three','four']
def decode(r):
    return bytes.fromhex(r['reply_hex']).decode('utf8','replace').strip() if r['stopped']=='1' else ''
rows=[]
for tag in ['orig','lean','syllables','guarded']:
    b=read('results/specialist/rep_'+tag+'.csv')
    for field,keys in [('gold',labels),('template',['In','Pronunciation','I','If'])]:
        for label in keys:
            group=[(x,decode(y)) for x,y in zip(t,b) if x[field]==label]
            assert len(group)==24
            answers=[v for r,v in group]
            counts={k:answers.count(k) for k in labels}
            rows.append(dict(tag=tag,field=field,label=label,n=len(group),correct=sum(x['gold']==y for x,y in group),**counts,other=len(group)-sum(counts.values())))
save(rows,'results/specialist/subgroups.csv')
