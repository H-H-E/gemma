from common import *
import subprocess
full=(1<<35)-1
masks={f'first{i}':(1<<i)-1 for i in (0,4,8,12,16,24,32,35)}
masks.update({f'last{i}':full^((1<<(35-i))-1) for i in (8,16,24)})
masks['middle']=((1<<24)-1)^((1<<8)-1)
sample=read('results/impact.csv')[::64]
assert len(sample)==96
scores=[]
for tag,mask in masks.items():
    with open('logs/curve'+tag,'w') as f:
        r=subprocess.run(['work/impact',str(SRC),'work/pca.q5','96',str(mask)],input=''.join(x['id']+'\n' for x in sample),stdout=subprocess.PIPE,stderr=f,text=True,check=True)
    rows=list(csv.DictReader(r.stdout.splitlines()))
    assert [r['id'] for r in rows]==[r['id'] for r in sample]
    for r in rows:scores.append(dict(group=tag,mask=mask,**r))
    print(tag,round(float(np.mean([float(r['kl_nats']) for r in rows])),5),sum(r['top1']!=r['top0'] for r in rows),flush=True)
    if tag=='first35':assert all(abs(float(x['kl_nats']))<1.e-7 for x in rows)
    save(scores,'results/layers.csv')
