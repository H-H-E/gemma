"""Train a supervised rank-four update to Gemma's four selected LM head rows."""
from fit import quantize,load
from common import *
from scipy.optimize import minimize
from scipy.special import logsumexp
import struct

LABELS=['one','two','three','four']
CAP=30.
def raw(z):
    return CAP*np.arctanh(np.clip(z/CAP,-.99999999,.99999999))
def cap(z):
    return CAP*np.tanh(z/CAP)
def inputs():
    data=read('specialist/train.tsv')+read('specialist/val.tsv')
    y=np.array([LABELS.index(r['gold']) for r in data])
    r=read('results/specialist/tune.csv')
    keys=[int(r[0]['t'+str(i)]) for i in range(4)]
    assert len(r)==len(y)==80 and all([int(e['t'+str(i)]) for i in range(4)]==keys for e in r)
    z=np.array([[float(k['z'+str(i)]) for i in range(4)] for k in r])
    other=np.array([float(k['other']) for k in r])
    h=np.fromfile('work/tune.hidden',dtype='<f4').astype(float).reshape(80,1536)
    old,ids=load('lean')
    b=ids[:,2]
    ix=np.flatnonzero((b==107)&(np.roll(b,1)==4368)&(np.roll(b,2)==105))
    assert len(ix)==72
    return y,raw(z),other,keys,h,old[ix]
def metrics(x,logits,other,y,mat):
    chosen=cap(logits+x@mat.T)
    m=np.column_stack([chosen,other])
    return int((m.argmax(1)==y).sum()),float((logsumexp(m,axis=1)-chosen[np.arange(len(y)),y]).mean())
def main():
    y,z,b,keys,x,reserve=inputs()
    assert np.isfinite(x).all()
    n=64
    s=100.
    # Use an orthonormal basis for the span containing all unconstrained optima.
    # The optimization and validation environments are kept separate.
    basis,_=np.linalg.qr(np.concatenate([x[:n],reserve]).T)
    x0=x[:n]@basis/s
    length=x0.shape[1]
    r0=reserve@basis/s
    def optimize(lam,safety):
        def fun(v):
            w=v.reshape(4,length)
            logits=cap(z[:n]+x0@w.T)
            m=np.column_stack([logits,b[:n]])
            lse=logsumexp(m,axis=1,keepdims=True)
            loss=lse.sum()-logits[np.arange(n),y[:n]].sum()
            grad=np.exp(logits-lse)
            grad[np.arange(n),y[:n]]-=1.
            grad*=1-(logits/CAP)**2
            marginal=r0@w.T
            value=loss+.5*lam*(w*w).sum()+.5*safety*(marginal*marginal).sum()
            g=grad.T@x0+lam*w+safety*marginal.T@r0
            return value,g.ravel()
        sol=minimize(fun,np.zeros(4*length),jac=True,method='L-BFGS-B',options={'maxiter':4000,'ftol':1.e-10,'gtol':1.e-5})
        assert sol.success,sol.message
        return quantize(sol.x.reshape(4,length)@basis.T/s)
    rows=[];wires=[]
    for lam in (0.,.001,.01,.1,1.,10.):
        for guard in ((0.,.1) if lam>0 else (0.,)):
            if lam>0:wire,mat=optimize(lam,guard)
            else:wire,mat=None,np.zeros((4,1536))
            cor0,l0=metrics(x[:n],z[:n],b[:n],y[:n],mat)
            cor1,l1=metrics(x[n:],z[n:],b[n:],y[n:],mat)
            rows.append(dict(ridge=lam,preservation=guard,train_correct=cor0,train_proxy_nll=l0,val_correct=cor1,val_proxy_nll=l1,
                             reserve_logit_rms=float(np.sqrt(np.mean((reserve@mat.T)**2)))))
            wires.append(wire)
    save(rows,'results/specialist/validation.csv')
    # Select a nonzero intervention for a paired study even if the identity wins.
    key=lambda i:(-rows[i]['val_correct'],rows[i]['val_proxy_nll'],rows[i]['reserve_logit_rms'])
    best=min(range(1,len(rows)),key=key)
    safe=min(range(1,len(rows)),key=lambda i:(-rows[i]['val_correct'],rows[i]['reserve_logit_rms'],rows[i]['val_proxy_nll']))
    for name,best in [('syllables',best),('guarded',safe)]:
        blob=struct.pack('<8s4i',b'SYLRANK4',*keys)+wires[best].tobytes()
        p=Path('work/'+name+'.q4')
        p.write_bytes(blob)
        meta=dict(k=best,selected=rows[best],identity=rows[0],rank=4,keys=keys,label_words=LABELS,applied='first answer position, every prompt',format='Q4_K',bytes=len(blob),sha256=digest(p),beats_identity_on_validation=key(best)<key(0))
        print(meta,flush=True)
        meta['adapter_base64']=base64.b64encode(blob).decode()
        Path('recipes/'+name+'.json').write_text(json.dumps(meta,indent=2)+'\n')
    files=['recipes/guarded.json','recipes/syllables.json','special.cpp','special_fit.py','special_inputs.py','results/specialist/validation.csv']+['specialist/'+name+'.tsv' for name in ['train','val','test','test-controls']]
    Path('results/specialist/frozen.json').write_text(json.dumps({k:digest(k) for k in files},indent=2)+'\n')
if __name__=='__main__':main()
