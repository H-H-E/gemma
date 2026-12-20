"""Reduced-rank ridge distillation on a fixed, tied output basis. No evaluation labels."""
from common import *
from pca import lib
from scipy.linalg import solve,eigh
import sys,struct,time

D=1536
def quantize(factors):
    x=np.require(factors,dtype='<f4',requirements=['C'])
    wire=np.empty((len(x),864),'u1')
    approx=np.empty_like(x)
    lib.convert(0,12,x.ctypes.data,wire.ctypes.data,len(x),D)
    lib.convert(12,0,wire.ctypes.data,approx.ctypes.data,len(x),D)
    assert np.isfinite(approx).all()
    return wire,approx.astype('f8')

def fit(x,y,lamb,rmax=64):
    # Positive ridge on a column-standardized design without an intercept.
    scale=np.sqrt(np.mean(x*x,axis=0)+.01)
    z=x/scale
    g=z.T@z
    g.flat[::D+1]+=lamb*len(x)
    f=z.T@y
    p=solve(g,f,assume_a='pos',check_finite=False)
    _,v=eigh(f.T@p,subset_by_index=[D-rmax,D-1],check_finite=False)
    v=v[:,::-1]
    v*=np.sign(v[np.abs(v).argmax(axis=0),np.arange(rmax)])[None,:]
    A=(p@v).T/scale
    B=v.T
    return quantize(np.vstack((A,B)))

def predict(x,AB,r):
    A,B=np.split(AB,2)
    return (x@A[:r].T)@B[:r]
def l2(u):return float(np.sum(u*u))
def load(name):
    a=read('work/'+name+'_train.loss.csv')
    h=np.fromfile('work/'+name+'_train.hidden','<f4').reshape(-1,D).astype(float)
    assert len(a)==len(h)==3858 and np.isfinite(h).all()
    return h,np.asarray([[int(r[k]) for k in ['doc','pos','input','target']] for r in a])
def run(tag):
    start=time.monotonic()
    h,ids=load('orig')
    x,ii=load(tag)
    assert np.array_equal(ii,ids)
    y=h-x
    # Split by document, preserving the dependence within a sequence.
    doc=ids[:,0]
    val=doc%5==1
    tests=[]
    for lam in (.01,.1,1.,10.,100.):
        raw,ab=fit(x[~val],y[~val],lam)
        for rank in (4,16,32,64):
            z=predict(x[val],ab,rank)
            target=y[val]
            g=float(np.clip(np.sum(z*target)/max(1.e-12,l2(z)),0.,1.))
            tests.append(dict(tag=tag,ridge=lam,rank=rank,strength=g,
                       full_improvement=1-l2(z-target)/l2(target),
                       improvement=1-l2(g*z-target)/l2(target)))
    save(tests,'results/'+tag+'_validation.csv')
    best=max(tests,key=lambda a:a['improvement'])
    # If cross-validation favors an identity map, still evaluate a nonzero
    # explicit ablation. This is never counted as evidence for an improvement.
    fallback=best['strength']<.01
    if fallback:best=max(tests,key=lambda a:a['full_improvement'])
    rank=best['rank']
    strength=1. if fallback else best['strength']
    raw,ab=fit(x,y,best['ridge'])
    left,right=np.split(raw,2)
    data=struct.pack('<8sif',b'PLORA001',rank,strength)+left[:rank].tobytes()+right[:rank].tobytes()
    f=Path('work/'+tag+'.lora')
    f.write_bytes(data)
    before=np.sum(y**2,axis=1)
    meta=dict(tag=tag,kind='reduced rank tied-head residual',format='Q4_K',rank=rank,
      ridge=best['ridge'],gain=float(np.float32(strength)),forced_control=fallback,
      training_positions=len(x),training_documents=len(set(doc)),positions_changed=int((before>0).sum()),
      documents_changed=len(set(doc[before>0])),validation_positions=int(val.sum()),
      validation_improvement=best['improvement'],train_improvement=1.-l2(strength*predict(x,ab,rank)-y)/l2(y),
      bytes=len(data),sha256=digest(f),seconds=time.monotonic()-start)
    print(meta,flush=True)
    meta['adapter_base64']=base64.b64encode(data).decode()
    Path('recipes/'+tag+'_lora.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':run(sys.argv[1])
