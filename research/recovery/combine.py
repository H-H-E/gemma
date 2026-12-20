"""Transfer the preselected regularized head without adjusting it on the 21,984-row model."""
from common import *
import sys
OUT=Path('results/combined')
def panels():
    q=read('blind3/prompts.tsv');key={r['id']:r['gold'] for r in read('blind3/gold.tsv')}
    for r in q:r['gold']=key[r['id']]
    return {'replication':read('specialist/replication/test.tsv'),
            'controls':read('specialist/replication/controls.tsv'),'third':q}
def frozen():
    files=['results/bridge_lock.json','results/specialist/rep_frozen.json','recipes/guarded.json','recipes/bridge.json','special.cpp','combine.py','combine.sh']
    req={k:digest(k) for k in files}
    text=''.join(r['prompt']+'\n' for group in panels().values() for r in group)
    req['ordered_prompts_sha256']=hashlib.sha256(text.encode()).hexdigest()
    p=OUT/'frozen.json'
    if not p.exists():
        OUT.mkdir(exist_ok=True)
        p.write_text(json.dumps(req,indent=2)+'\n')
        Path('work/combined.prompts').write_text(text)
    assert json.loads(p.read_text())==req
def analysis():
    a,b=[read(OUT/(tag+'.csv')) for tag in ('bridge','bridge_guarded')]
    golds=panels()
    rows=[]
    assert len(a)==len(b)==sum(map(len,golds.values()))==144
    start=0
    for group,labels in golds.items():
        orig=read('results/blind3/orig.chat.csv') if group=='third' else read('results/specialist/rep_orig.csv')[start:start+len(labels)]
        o,c,d=[],[],[];changes=0
        def ok(r,item):
            return int(r['stopped']=='1' and bytes.fromhex(r['reply_hex']).decode('utf8','replace').strip()==item['gold'])
        for i,r in enumerate(labels):
            m,n=a[i+start],b[i+start]
            assert int(m['doc'])==int(n['doc'])==i+start and m['n']==n['n']
            assert abs(float(m['other'])-float(n['other']))<1e-4
            if m['top']==n['top']:assert m['reply_hex']==n['reply_hex']
            o.append(ok(orig[i],r));c.append(ok(m,r));d.append(ok(n,r))
            changes+=m['reply_hex']!=n['reply_hex']
        start+=len(labels)
        rows.append(dict(group=group,n=len(labels),original=sum(o),bridge=sum(c),bridge_guarded=sum(d),changed=changes,
                         lost=sum(x>y for x,y in zip(c,d)),gained=sum(x<y for x,y in zip(c,d)),
                         pruned_away=sum(x>y for x,y in zip(o,c)),recovered=sum(x>y and z for x,y,z in zip(o,c,d)),
                         original_correct_lost=sum(x>y for x,y in zip(o,d))))
    save(rows,OUT/'summary.csv')
    print((OUT/'summary.csv').read_text())
if __name__=='__main__':
    frozen()
    if 'prepare' not in sys.argv:analysis()
