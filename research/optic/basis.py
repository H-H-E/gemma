"""CPU adaptation of OPTIC's output-metric initializer, with a fixed Q5_K decoder."""
from common import *
from pca import convert
import time
T0=time.monotonic()
def note(*x):print(round(time.monotonic()-T0,2),*x,flush=True)
TIER=os.getenv('OPTIC_TIER')=='1'
W=Path('work/tier' if TIER else 'work')
L=35
D=8960
G=170 if TIER else 140
R=G*4
from control_ids import SPECIAL
def table():
    return np.memmap(SRC,'u1','r',offset=43352064,shape=(N,6160))
def q5(x):
    a=convert(np.ascontiguousarray(x).reshape(-1,256),True)
    return a,convert(a,False).reshape(x.shape)
def left(m,x):
    return (m@x.reshape(L,256,-1)).reshape(D,-1)
def allocate(vals):
    # OPTIC's greedy log-volume balancing of 4-dimensional groups
    slots=[[] for _ in range(G)]
    sums=np.zeros(G)
    for k,v in enumerate(vals):
        j=sums.argmin()
        slots[j].append(k)
        sums[j]+=np.log(max(float(v),1e-12))
        if len(slots[j])==4:sums[j]=np.inf
    return np.ravel(slots)
def fit():
    ids=np.fromfile(W/'ids.i32','<i4')
    gate=np.memmap(W/'gates.f32','f4','r',shape=(len(ids),35,256))
    assert len(ids)==3858 and np.isfinite(gate).all()
    if (ROOT/'work/orig_train.loss.csv').exists():
        assert np.array_equal(ids,[int(r['input']) for r in read(ROOT/'work/orig_train.loss.csv')])
    meta=json.loads((W/'source-meta.json').read_text())['tensors']
    assert meta['per_layer_token_embd.weight'][1:]==[[8960,N],13,43352064,1614807040]
    mats=[];gram=[]
    for j in range(L):
        _,shape,ty,off,_=meta[f'blk.{j}.proj.weight']
        assert ty==0 and shape==[256,1536]
        w=np.memmap(SRC,'<f4',mode='r',offset=off,shape=(1536,256)).astype('f8')
        g=gate[:,j].astype('f8')
        # Match official ratio of real context to synthetic all-ones gates.
        m=(g.T@g/len(g)*786432+262144+55200)/1103776
        gram.append(w.T@w)
        mats.append(gram[-1]*m)
    M=np.array(mats)
    e,u=np.linalg.eigh(M)
    e=np.maximum(e,e.max(1)[:,None]*1e-6)
    root=lambda a:((u*a[:,None,:])@u.transpose(0,2,1)).astype('f4')
    T,I,M=root(np.sqrt(e)),root(1/np.sqrt(e)),root(e)
    if TIER:
        core,code,eng,_=corpus()
        freq=core+6.25*code+3e6*eng+16.*np.load(ROOT/'work/synth.npy')
        freq[SPECIAL]=-1
        high=np.zeros(N,'u1')
        high[np.argsort(-freq,kind='stable')[:110411]]=1
        np.save(W/'high.npy',high)
    note('metric',float(e.min()),float(e.max()))
    rng=np.random.default_rng(0)
    table0=table()
    idx=rng.permutation(N)
    train=np.unique(np.r_[idx[:14336],ids,SPECIAL])
    val=np.setdiff1d(idx[14336:16384],train)
    x=convert(table0[train],False)
    muq,mu=q5(x.mean(axis=0,dtype='f8').astype('f4'))
    x=np.ascontiguousarray(left(T,(x-mu).T).T)
    q=rng.standard_normal((D,R+32),dtype='f4')
    for i in range(3):
        q=np.linalg.qr(x.T@(x@q),mode='reduced')[0]
        note('power',i)
    y=x@q
    v,F=np.linalg.eigh((y.T@y)/len(x))
    order=np.arange(R) if TIER else allocate(v[::-1][:R])
    b=q@F[:,::-1][:,:R][:,order]
    b*=np.sign(b[np.abs(b).argmax(axis=0),np.arange(R)])
    b=left(I,b)
    # One Q5_K 256-value block per latent per layer.
    bq,bt=q5(b.T)
    b=bt.T.copy()
    mb=left(M,b)
    A=b.T@mb
    A=(A+A.T)*.5
    A.flat[::R+1]+=1e-8*A.diagonal().mean()
    P=mb@np.linalg.inv(A)
    stats=dict(positions=len(ids),unique=int(len(np.unique(ids))),sample_rows=len(train),holdout=len(val),
               seed=0,gate_sha256=digest(W/'gates.f32'),id_sha256=digest(W/'ids.i32'),
               min_eig=float(e.min()),max_eig=float(e.max()),groups=G,subdim=4)
    np.savez(W/'basis.npz',mu=mu,muq=muq,bq=bq,b=b,A=A,M=M,P=P,gram=np.array(gram,'f4'),train=train,val=val)
    stats['basis_seconds']=time.monotonic()-T0
    (W/'basis.json').write_text(json.dumps(stats,indent=2)+'\n')
    note('basis',stats)
if __name__=='__main__':fit()
