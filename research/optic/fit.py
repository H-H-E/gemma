"""Q5_K constrained CPU product quantization and latent coordinate descent."""
from basis import *
import ctypes as C
lib=C.CDLL(str((W/'assign.so').resolve()))
P0=C.c_void_p
lib.nearest.argtypes=[C.c_int,C.c_int,P0,P0,P0]
lib.nearest.restype=None
lib.icd.argtypes=[C.c_int,C.c_int,P0,P0,P0,P0,P0]
lib.icd.restype=C.c_long
def args(*xs):
    assert all(x.flags.c_contiguous and x.dtype in ('f4','u1') for x in xs)
    return [x.ctypes.data for x in xs]
def nearest(z,book):
    c=np.empty((len(z),G),'u1')
    lib.nearest(len(z),G,*args(z,book,c))
    return c
def decode(c,book):
    return book[np.arange(G),c].reshape(-1,R)
def active_groups():
    if TIER:return np.where(np.load(W/'high.npy'),G,136).astype('u1')
    return np.full(N,G,'u1')
def optimize(c,z,book,A,active):
    w=np.empty((G,256,5),'f4')
    w[:,:,:4]=book
    for j,cb in enumerate(book):
        sl=slice(j*4,j*4+4)
        w[j,:,4]=((cb@A[sl,sl])*cb).sum(1)
    resid=decode(c,book)-z
    h=np.ascontiguousarray(resid@A)
    start=float(np.sum(resid*h,dtype='f8'))
    changed=[lib.icd(len(z),G,*args(w,A,c,h,active)) for _ in range(2)]
    r=decode(c,book)-z
    end=float(np.sum((r@A)*r,dtype='f8'))
    assert end<=start*1.000001
    return changed,start,end
def lloyd(z,active):
    rng=np.random.default_rng(0);x=z.reshape(-1,G,4)
    book=np.stack([x[rng.choice(len(x),256,replace=False),j] for j in range(G)])
    if TIER:
        high=active==G
        base0=x[~high,136:].mean(axis=0)
        for j in range(136,G):
            book[j,0]=base0[j-136]
            book[j,1:]=x[rng.choice(np.flatnonzero(high),255,replace=False),j]
    log=[]
    for i in range(25):
        codes=nearest(z,book)
        if TIER:codes[~high,136:]=0
        if i in (0,4,9,14,19,24):
            err=float(np.mean((z-decode(codes,book))**2))
            note('Lloyd',i,err);log.append(dict(iteration=i,latent_mse=err))
        # sums in float64, empty bins retain their previous center
        for j in range(G):
            id0=codes[:,j].astype('i8');count=np.bincount(id0,minlength=256)
            for k in range(4):
                s=np.bincount(id0,weights=x[:,j,k],minlength=256)
                np.divide(s,count,out=book[j,:,k],where=count>0)
        if TIER:book[136:,0]=base0
    return book,log
def run():
    with np.load(W/'basis.npz') as q:
        mu,P,A,train=[np.ascontiguousarray(q[k]) for k in ('mu','P','A','train')]
    stats=json.loads((W/'basis.json').read_text())
    tab=table()
    # Store only scores as scratch, never instantiate the full 9 GB FP32 table.
    z=np.lib.format.open_memmap(W/'z.npy','w+','f4',shape=(N,R))
    for i in range(0,N,2048):
        z[i:i+2048]=(convert(tab[i:i+2048],False)-mu)@P
        if i%65536==0:note('projected',i)
    z.flush()
    active=active_groups()
    book,stats['lloyd']=lloyd(z[train],active[train])
    cbq,cb=q5(book)
    np.save(W/'books.npy',cbq)
    note('books')
    codes=nearest(z,cb)
    if TIER:codes[active<G,136:]=0
    np.save(W/'initial.npy',codes)
    note('assigned')
    changed=np.zeros(2,'i8');before=after=0.
    for i in range(0,N,8192):
        sl=slice(i,i+8192)
        d,s,e=optimize(codes[sl],z[sl],cb,A,active[sl])
        changed+=d;before+=s;after+=e
    np.save(W/'codes.npy',codes)
    stats.update(changed=changed.tolist(),icd_initial_error=before/N,icd_final_error=after/N,fit_seconds=time.monotonic()-T0)
    note('ICD',changed,before/N,after/N)
    (W/'fit.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':run()
