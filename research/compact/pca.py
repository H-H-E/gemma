"""Train a 256-dimensional shared PLE basis and encode all token rows in Q5_K."""
import ctypes as C,json,os,time
import numpy as np
from pathlib import Path
from ple import ROW,header,TABLE
from compact import N,START,sha
BASE=Path(os.environ['BASE'])
SRC=BASE/'Q4_0.gguf'
DIR=Path('work')
lib=C.CDLL(str((DIR/'quant.so').resolve()))
lib.convert.argtypes=[C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_int]
lib.convert.restype=None


def convert(x,quant):
    x=np.ascontiguousarray(x,dtype=np.float32 if quant else np.uint8)
    n,w=x.shape
    assert w%(256 if quant else 176)==0
    d=w if quant else w//176*256
    out=np.empty((n,d//256*176 if quant else d),dtype=np.uint8 if quant else np.float32)
    lib.convert(0 if quant else 13,13 if quant else 0,x.ctypes.data,out.ctypes.data,n,d)
    return out


def main():
    start=time.monotonic()
    _,(fld,tt,_)=header(SRC)
    offset=START+tt[TABLE][3]
    ple=np.memmap(SRC,'u1',mode='r',offset=offset,shape=(N,ROW))
    rng=np.random.default_rng(4959)
    ids=np.flatnonzero(np.frombuffer(fld['token_type'][-1],'<i4')==1)
    rng.shuffle(ids)
    train=np.sort(ids[:8192])
    hold=np.sort(ids[8192:12288])
    x=convert(ple[train],False)
    mean=convert(x.mean(axis=0,keepdims=True,dtype=np.float64),True)
    mu=convert(mean,False)
    x-=mu
    # Randomized range finder with two power iterations and oversampling.
    q=rng.standard_normal((x.shape[1],288),dtype='f4')
    for _ in range(3):
        q=np.linalg.qr(x.T@(x@q),mode='reduced')[0]
    y=x@q
    value,vec=np.linalg.eigh(y.T@y)
    v=q@vec[:,::-1][:,:256]
    # Standardize the signs before re-quantizing.
    v*=np.sign(v[np.abs(v).argmax(axis=0),np.arange(256)])[None,:]
    w=convert(v,True)
    what=convert(w,False)
    # Fit least-squares scores against the actual dequantized basis.
    projection=(what@np.linalg.inv(what.T@what)).astype('f4')
    del x,y,q
    print('fitted',round(time.monotonic()-start,3),flush=True)
    val=convert(ple[hold],False)
    code=convert((val-mu)@projection,True)
    rec=mu+convert(code,False)@what.T
    norm=lambda a:float(np.sum(a*a,dtype=np.float64))
    info=dict(seed=4959,rank=256,train=len(train),holdout=len(hold),
              r2=1-norm(val-rec)/norm(val-mu),relative_mse_vs_zero=norm(val-rec)/norm(val))
    print(info,flush=True)
    coeff=DIR/'pca.q5'
    with open(coeff,'wb') as out:
        out.write(mean.tobytes())
        out.write(w.tobytes())
        for i in range(0,N,2048):
            group=convert(ple[i:i+2048],False)
            out.write(convert((group-mu)@projection,True).tobytes())
            if i%65536==0:print('encoded',i,round(time.monotonic()-start,3),flush=True)
    info['sha256']=sha(coeff)
    info['bytes']=coeff.stat().st_size
    info['seconds']=time.monotonic()-start
    Path('results/pca.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)
if __name__=='__main__':main()
