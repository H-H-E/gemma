"""One follow-up at 50% vs the equally encoded original after observing the first two panels."""
from build import *
import unicodedata
def refine(fields):
    # Preserve everything exact in the lean candidate. Add high-priority script
    # tokens to repair the largest group regression within a same-codec cap.
    plans=dict(allocate(fields))
    mask=plans['lean'].copy()
    candidates=plans['script']&~mask
    core,code,eng,freq=corpus()
    w=[r.decode().replace('▁',' ').strip() for r in fields['tokens'][-1]]
    idx=np.arange(N)
    short=np.array([not t.isascii() and len(t)<=3 for t in w])
    singleton=np.array([len(t)==1 and not t.isascii() for t in w])
    mark=np.array([bool(t) and any(unicodedata.category(c).startswith('M') for c in t) for t in w])
    synth=np.load('work/synth.npy')
    klprior=np.ones(N)
    rows=read('results/impact.csv')
    j=np.array([int(r['id']) for r in rows])
    v=np.array([float(r['kl_nats']) for r in rows])
    klprior[j]=np.clip(((v+.2)/(np.median(v)+.2))**.35,.7,1.8)
    risk=(freq+4*np.minimum(np.sqrt(synth),4))*klprior
    risk+=9.*short/(1+idx/20000.)+4.4*singleton+3*mark
    eligible=idx[candidates]
    ranked=eligible[np.argsort(-risk[eligible],kind='stable')]
    addition=21984-int(mask.sum())
    mask[ranked[:addition]]=True
    assert mask.sum()==21984 and (mask[plans['lean']]).all()
    size=1489526519+5984*(int(mask.sum())-31389)
    assert size+3480<=json.loads(Path('results/control.json').read_text())['bytes']//2
    print('Total',int(mask.sum()),'bytes',size,'short non-Latin or accented additions',int(short[ranked[:addition]].sum()),flush=True)
    return mask
if __name__=='__main__':
    meta=header(SRC)
    mask=refine(meta[1][0])
    make('bridge',mask,meta)
