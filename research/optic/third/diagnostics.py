"""Score the two-rate whole-row arm on the reused stress questions and CPU stream."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from common import *
import statistics as st
D=Path('results/third')
t=read('stress/texts.tsv')
qs=read('stress/prompts.tsv')
gold={i['id']:i['gold'] for i in read('stress/gold.tsv')}
def check(folder,tag):
    r=read(folder/(tag+'.chat.csv'))
    assert len(r)==32
    return np.array([v['stopped']=='1' and bytes.fromhex(v['reply_hex']).decode(errors='replace').strip()==gold[q['id']] for q,v in zip(qs,r)])
z=check(D,'tier_restore');ref=check(Path('results/raw'),'ref')
x=read(D/'tier_restore.loss.csv');y=read('results/raw/ref.loss.csv')
assert len(x)==len(y)==495 and all(all(u[k]==v[k] for k in ['doc','pos','input','target']) for u,v in zip(x,y))
nll=lambda a:sum(float(r['nll']) for r in a)
speed=read(D/'speed.csv')
assert len(speed)==4 and all(r['steps']=='12' for r in speed)
med=lambda k:st.median(float(s[k]) for s in speed[1:])
o=dict(tag='tier_restore',greedy=int(z.sum()),lost=int((ref&~z).sum()),gained=int((~ref&z).sum()),
       bpb=round(float(nll(x)/np.log(2)/sum(len(r['text'].encode()) for r in t)),7),
       bpb_delta=round((nll(x)/nll(y)-1)*100,5),prefill_ms=med('first_ms'),tokens_s=med('tps'),
       peak_mib=round(max(float(r['peak_kib']) for r in speed)/1024,2))
print(o);save([o],D/'diagnostics.csv')
