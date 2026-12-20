"""Whole-token and layer-budget candidates. No development or test text used."""
from basis import *
from fit import decode
from pack import *
from ple import header
def codec(j):
    if j==0:
        a=np.load(W/'basis.npz')
        return a['muq'],a['bq'],np.load(W/'books.npy'),np.load(W/'codes.npy')
    a=np.load(W/f'cycle{j}.npz')
    return tuple(a[k] for k in ('muq','bq','cbq','codes'))
def resources():
    core,code,eng,f=corpus()
    raw=core+code.astype('f8')*6.25+3e6*eng
    idx=np.arange(N)
    synth=np.load(ROOT/'work/synth.npy')
    # Same observations, simple pooled count vs impact, script and compositional priors.
    raw+=16.*synth
    prior=f+4*np.minimum(np.sqrt(synth),4)
    fields=header(SRC)[1][0]
    names=[t.decode().replace('▁',' ').strip() for t in fields['tokens'][-1]]
    short=np.array([not t.isascii() and len(t)<=3 for t in names])
    risk=prior+8.*short/(1+idx/20000.)+3.5*np.array([not t.isascii() and len(t)==1 for t in names])
    imp=read(ROOT/'results/impact.csv')
    ids=np.array([int(e['id']) for e in imp])
    kl=np.array([float(e['kl_nats']) for e in imp])
    risk[ids]*=np.clip(((kl+.2)/(.2+np.median(kl)))**.35,.7,1.8)
    recipe=json.loads((ROOT/'recipes/bridge.json').read_text())
    known=np.frombuffer(zlib.decompress(base64.b64decode(recipe['depth_base64'])),'u1')==35
    risk+=known*1.7
    raw[SPECIAL]=risk[SPECIAL]=1e9
    return raw,risk,known
def top(r,k):
    return np.argsort(-r,kind='stable')[:k]
def whole(ids):
    m=np.zeros(N,'<u8');m[ids]=FULL
    return m
def blockplan(body,risk,errors,eligible,fraction,pinned):
    # Exact common rows first. For all remaining candidates, take marginal
    # per-layer error savings. Count each sparse directory entry once.
    base=whole(top(risk,pinned))
    sel=~base[eligible].astype(bool)
    ix=eligible[sel]
    budget=int(ORIG*fraction)-body-FIXED-pinned*6172
    cost=risk[ix,None]**1.7*np.power(errors[sel]+.005,.65)
    order=np.argsort(-cost.ravel(),kind='stable')[:budget//176]
    ri=ix[order//35]
    first=np.unique(ri,return_index=True)[1]
    price=np.full(len(ri),176);price[first]+=12
    k=np.searchsorted(price.cumsum(),budget,side='right')
    np.bitwise_or.at(base,ri[:k],np.left_shift(np.uint64(1),(order[:k]%35).astype('u8')))
    return base
def main():
    cycle=json.loads(Path('results/fit.json').read_text())['selected_cycle']
    arrays=codec(cycle)
    with (W/'dictionary.bin').open('wb') as out:
        for a in arrays:
            assert a.dtype==np.uint8
            np.ascontiguousarray(a).tofile(out)
    size=bodybytes();K=(CUTOFF-size-FIXED)//6172
    out=[]
    def save1(name,m):
        assert (m[SPECIAL]==FULL).all()
        out.append(writemodel(name,m,size))
    save1('optic',whole(SPECIAL))
    raw,risk,known=resources()
    save1('frequency',whole(top(raw,K)))
    m=known.copy()
    m[top(np.where(m,-np.inf,risk),K-int(m.sum()))]=True
    save1('restore',whole(np.where(m)[0]))
    mu,b,cb,codes=arrays
    mu=convert(mu,False).ravel();b=convert(b,False).reshape(R,D);cb=convert(cb,False).reshape(G,256,4)
    eligible=top(risk,65536)
    M=np.load(W/'basis.npz')['M']
    def values(x):
        a=x.reshape(-1,L,256).transpose(1,0,2)
        return ((a@M)*a).sum(2).T
    # Relative layer error with a nonzero floor. Keeps high-norm layers
    # from winning purely because of projection units before RMS normalization.
    e=[]
    for group in np.array_split(eligible,64):
        x=convert(table()[group],False)
        y=decode(codes[group],cb)@b+mu
        v=values(x)
        e.append(values(y-x)/(v+.05*np.median(v,axis=0)))
    e=np.vstack(e)
    for name,f,p in [('spread',.5,8192),('small',.475,4096)]:
        save1(name,blockplan(size,risk,e,eligible,f,p))
    save(out,'results/sizes.csv')
    note('packed')
if __name__=='__main__':main()
