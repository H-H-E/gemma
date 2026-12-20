"""Directly addressable, variable-depth Q5_K per-token tables for Gemma 4 E2B."""
from pathlib import Path
import os,sys,json,base64,zlib,struct,shutil,subprocess
import numpy as np
from compact import N,START,sha
from ple import select,header,TABLE,ROW
Q=176
MEAN_AND_BASIS=(35+8960)*Q


def kv(key,data):
    return struct.pack('<Q',len(key))+key+struct.pack('<IIQ',9,0,len(data))+data


def build(src,meta,depth,dest,code=None):
    raw,(_,tt,end)=meta
    assert depth.shape==(N,) and depth.dtype==np.uint8 and depth.max()<=35 and depth[0]==35
    pca=code is not None
    lengths=depth+(depth<35)*int(pca)
    count=int(lengths.sum())
    slots=count+count%2
    offsets=lengths.cumsum()-lengths
    directory=np.column_stack([offsets,depth]).astype('<u4')
    aux=kv(b'gemma4.ple_prefix.v1',directory.tobytes())
    if pca:
        assert len(code)==MEAN_AND_BASIS+Q*N
        aux+=kv(b'gemma4.ple_basis.v1',code[:MEAN_AND_BASIS])
        codes=np.frombuffer(code,dtype='u1',offset=MEAN_AND_BASIS).reshape(N,Q)
    h=bytearray(raw[:end])
    struct.pack_into('<Q',h,16,57+int(pca))
    lo=tt[TABLE][3]
    shrink=N*ROW-Q*slots
    newpos={}
    for key,(p,shape,ty,off) in tt.items():
        if key==TABLE:
            struct.pack_into('<QQ',h,p,256,slots)
        newpos[key]=off-shrink*(off>lo)
        struct.pack_into('<Q',h,p+8*len(shape)+4,newpos[key])
    cut=min(p-12-len(name.encode()) for name,(p,*_) in tt.items())
    h[cut:cut]=aux
    h+=bytes(-len(h)%32)
    size=len(h)+src.stat().st_size-START-shrink
    temp=dest.with_suffix('.partial')
    if src.resolve()==dest.resolve(): raise ValueError('Cannot replace source')
    with src.open('rb') as f,temp.open('wb') as out:
        f.seek(START)
        out.write(h)
        out.write(f.read(lo))
        for i in range(0,N,2048):
            d=depth[i:i+2048]
            group=np.frombuffer(f.read(2048*ROW),np.uint8).reshape(2048,35,Q)
            if pca and (d<35).any():
                group=group.copy()
                idx=np.flatnonzero(d<35)
                group[idx,d[idx]]=codes[idx+i]
            out.write(group[np.arange(35)[None,:]<lengths[i:i+2048,None]].tobytes())
        out.write(bytes((slots-count)*Q))
        assert out.tell()==len(h)+lo+slots*Q
        shutil.copyfileobj(f,out,4<<20)
        assert out.tell()==size
    temp.replace(dest)
    hi=len(h)+lo+slots*Q
    tail=sorted((len(h)+newpos[n],q) for n,(_,_,q,_) in tt.items() if newpos[n]>lo)
    assert tail[0][0]==hi
    with dest.with_suffix('.layout').open('w') as f:
        print(len(h)+lo,hi,file=f)
        for (a,q),(b,_) in zip(tail,tail[1:]+[(size,None)]):
            print(q,a,b-a,file=f)
    return dict(ids=N,distinct_retained=int((depth==35).sum()),blocks=slots,bytes=size,
                header=len(h),sha256=sha(dest),pca=pca)


def policy(fields,tag):
    # Exact English rows plus a common prefix depth for the long tail.
    name,n,k=tag.split('_')
    guard=name.endswith('g')
    if name in ('pm','zm'):
        keep=select(fields,'mix'+n)
    elif name in ('pu','zu'):
        # Reserve space specifically for single Unicode characters, plus frequency.
        w=[v.decode().replace('▁',' ') for v in fields['tokens'][-1]]
        keep=select(fields,'hot'+n)|np.array([len(x)==1 and not x.isascii() for x in w])
    elif not guard:
        keep=select(fields,'hot'+n)
    else:
        w=[v.decode().replace('▁',' ') for v in fields['tokens'][-1]]
        counts=np.load('work/train.npz')
        freq=counts['wiki']+4*counts['ewt']
        typ=np.frombuffer(fields['token_type'][-1],'<i4')
        fixed=(np.arange(N)<512)|(typ!=1)
        # Keep short spelling fragments, non-ASCII singleton characters and syntax.
        special=np.array([len(x)==1 or
                    (x.isascii() and not x.startswith('<unused') and
                    (not x.strip().isalpha() or len(x.strip())<=2)) for x in w])
        risk=freq+np.array([(x.isascii() and len(x.strip())<=4)*2.0 for x in w])
        order=np.lexsort((np.arange(N),-risk,~special,~fixed))
        keep=np.zeros(N,bool)
        keep[order[:int(n)*1024]]=True
    return np.where(keep,35,int(k)).astype('u1'),name.startswith('p')


def run(tags):
    src=Path(os.environ['BASE'])/'Q4_0.gguf'
    data=header(src)
    for tag in tags:
        depth,pca=policy(data[1][0],tag)
        path=Path('work/'+tag+'.gguf')
        code=Path('work/pca.q5').read_bytes() if pca else None
        info=build(src,data,depth,path,code)
        print(tag,info,flush=True)
        cfg=dict(tag=tag,file=info,depth_base64=base64.b64encode(zlib.compress(depth.tobytes(),9)).decode())
        Path('recipes').mkdir(exist_ok=True)
        Path('recipes/'+tag+'.json').write_text(json.dumps(cfg,indent=2)+'\n')
        env=dict(os.environ,LD_LIBRARY_PATH=str(Path('work/reader').resolve())+':'+os.environ.get('LD_LIBRARY_PATH',''))
        with open('logs/'+tag+'.measure','w') as log:
            subprocess.run(['work/measure',str(path),'results/'+tag],stderr=log,env=env,check=True)
        print(tag,'completed',flush=True)
        if os.environ.get('RETAIN','all') not in ('all',tag):
            path.unlink()


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(sys.argv[2:])
    else:
        src,recipe,dest=map(Path,sys.argv[1:])
        cfg=json.loads(recipe.read_text())
        if dest.exists():raise FileExistsError(dest)
        depth=np.frombuffer(zlib.decompress(base64.b64decode(cfg['depth_base64'])),'u1')
        code=Path('work/pca.q5').read_bytes() if cfg['file']['pca'] else None
        info=build(src,header(src),depth,dest,code)
        if info!=cfg['file']: raise ValueError('Rebuilt file hash mismatch. PCA fits can vary across BLAS platforms.')
        print(json.dumps(info,indent=2))
