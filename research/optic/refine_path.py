"""Refine codebook and decoder by the frozen-gate pre-RMS projection loss.
This CPU-sized schedule is shorter than the authors' one, with quantization
and reassignment at the end of each cycle. No MCQ or stress inputs.
"""
from fit import *
lib.update.argtypes=[C.c_int,P0,P0,P0,P0]+[C.c_float]*4
lib.update.restype=None
def diff(y,g,w):
    # e = pred-target, g gates. Equivalent to 0.5 ||W(g * e)||^2
    # averaged over the batch and layers, since Gemma scales by 1/sqrt(2).
    a=(g*y).reshape(-1,L,256).transpose(1,0,2)
    return (a@w).transpose(1,0,2).reshape(-1,D)*g/(len(y)*L)
def adam(pars,grad,opt,step):
    nrm=np.sqrt(sum(float(np.vdot(g,g)) for g in grad))
    for p,d,(m,v),lr in zip(pars,grad,opt,(4e-5,1e-4,3e-4)):
        lib.update(p.size,*args(p,np.ascontiguousarray(d),m,v),
                   min(1.,1./(nrm+1e-12)),lr,1/(1-.9**step),1/(1-.999**step))
def reassign(tab,b,mu,book,M,codes):
    mb=left(M,b.T);A=b@mb;A=(A+A.T)*.5
    A.flat[::R+1]+=1e-8*A.diagonal().mean()
    P=mb@np.linalg.inv(A)
    active=active_groups()
    moves=np.zeros(2,'i8');e0=e1=0.
    for k in range(0,N,4096):
        sl=slice(k,k+4096)
        z=(convert(tab[sl],False)-mu)@P
        d,s,e=optimize(codes[sl],z,book,A,active[sl])
        moves+=d;e0+=s;e1+=e
    return dict(changed=moves.tolist(),start=e0/N,end=e1/N)
def run():
    with np.load(W/'basis.npz') as h:
        b=h['b'].T.copy();mu=h['mu'].copy();gram=h['gram'];M=h['M'];test=h['val']
    cb=convert(np.load(W/'books.npy'),False).reshape(G,256,4)
    codes=np.load(W/'codes.npy')
    rng=np.random.default_rng(101)
    ids=np.fromfile(W/'ids.i32','<i4')
    gate=np.memmap(W/'gates.f32','f4','r',shape=(len(ids),D))
    t=table();trace=[]
    # Reserve the last 512 training positions for a convergence check.
    # Mean gate statistics and initializer still use all training positions.
    rows=ids[-512:];ctx=gate[-512:]
    uniform=np.setdiff1d(np.arange(N),test)
    def measure(b0,m0,cb0):
        row={}
        for tag,I,g in (('context',rows,ctx),('uniform',test[:512],1.0),('control',SPECIAL,1.0)):
            x=convert(t[I],False);y=decode(codes[I],cb0)@b0+m0
            def ls(e):return float((e*diff(e,g,gram)).sum(dtype='f8'))
            row[tag]=ls(y-x)/ls(x)
        row['mix']=.7125*row['context']+.2375*row['uniform']+.05*row['control']
        return row
    first=measure(b,mu,cb);first.update(cycle=0,steps=0);trace.append(first)
    note('initial',first)
    for cycle in (1,2):
        pars=(b,mu,cb)
        opt=[(np.zeros_like(x),np.zeros_like(x)) for x in pars]
        for it in range(1,49):
            # 128 rows x 35 layers, near-official natural/identity/special proportions
            p=rng.integers(len(ids)-512,size=91)
            I=np.r_[ids[p],rng.choice(uniform,31),rng.choice(SPECIAL,6)]
            g=np.ones((len(I),D),'f4');g[:len(p)]=gate[p]
            x=convert(t[I],False)
            z=decode(codes[I],cb)
            e=z@b+mu-x
            h=diff(e,g,gram)
            gcb=np.zeros_like(cb)
            np.add.at(gcb,(np.arange(G),codes[I]),(h@b.T).reshape(-1,G,4))
            adam(pars,(z.T@h,h.sum(0),gcb),opt,it)
            if it%24==0:note('cycle',cycle,'step',it,'loss',float((h*e).sum()*.5))
        bq,b=q5(b);muq,mu=q5(mu);cq,cb=q5(cb)
        note('projected back to Q5_K',cycle)
        moved=reassign(t,b,mu,cb,M,codes)
        stats=measure(b,mu,cb)
        stats.update(cycle=cycle,steps=48*cycle,icd=moved)
        np.savez(W/f'cycle{cycle}.npz',muq=muq,bq=bq,cbq=cq,codes=codes)
        note('measured',stats)
        trace.append(stats)
    best=min(trace,key=lambda x:x['mix'])['cycle']
    stats=json.loads((W/'fit.json').read_text())
    stats.update(refinement=trace,selected_cycle=best,adam_seconds=time.monotonic()-T0)
    Path('results/tier_fit.json' if TIER else 'results/fit.json').write_text(json.dumps(stats,indent=2)+'\n')
    note('selected',best)
if __name__=='__main__':run()
