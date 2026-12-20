"""Cross-check reconstructed CPU rows against a separate NumPy implementation."""
from common import *
from pca import convert
import struct,subprocess
rng=np.random.default_rng(1010)
src=np.memmap(SRC,'u1','r',offset=43352064,shape=(N,6160))
def test(name):
    p=Path(f'work/{name}.ople')
    with p.open('rb') as f:
        magic,n,d,g,sub,count,nblocks=struct.unpack('<8s6I',f.read(32))
        def pull(k):
            return convert(np.fromfile(f,dtype='u1',count=k//256*176).reshape(-1,176),False).reshape(-1)
        mu=pull(d)
        b=pull(d*4*g).reshape(4*g,d)
        cb=pull(g*256*4).reshape(g,256,4)
        if g==140:codes=np.fromfile(f,'u1',count=n*g).reshape(n,g)
        else:
            codes=np.zeros((n,g),'u1')
            codes[:,:136]=np.fromfile(f,'u1',n*136).reshape(n,-1)
            top=np.fromfile(f,'<u4',110411)
            codes[top,136:]=np.fromfile(f,'u1',110411*34).reshape(-1,34)
        ix=np.fromfile(f,[('id','<u4'),('mask','<u8')],count)
    masks=np.zeros(n,'<u8')
    masks[ix['id']]=ix['mask']
    ids=[]
    for pool in (np.flatnonzero(masks==0),np.flatnonzero(masks==(1<<35)-1),np.flatnonzero((masks!=0)&(masks!=(1<<35)-1))):
        ids+=rng.choice(pool,size=min(48,len(pool)),replace=False).tolist()
    if g==170:ids+=top[:24].tolist()
    data=subprocess.check_output(['work/row_dump',p],input=(' '.join(map(str,ids))+'\n').encode())
    actual=np.frombuffer(data,'f4').reshape(-1,35,256)
    pred=(cb[np.arange(g),codes[ids]].reshape(len(ids),4*g)@b+mu).reshape(-1,35,256)
    exact=convert(src[ids],False).reshape(-1,35,256)
    mask=((masks[ids,None]>>np.arange(35,dtype='u8'))&1).astype(bool)
    assert np.array_equal(actual[mask],exact[mask])
    err=np.max(np.abs(actual[~mask]-pred[~mask]))
    assert np.isfinite(err) and err<5e-6
    return dict(name=name,samples=len(ids),exact_blocks=int(mask.sum()),approx_blocks=int((~mask).sum()),max_abs_cold=float(err))
save([test(a) for a in ['optic','tiered','frequency','restore','spread','small','micro']],'results/decoder.csv')
