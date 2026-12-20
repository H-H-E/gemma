"""Keep the entire original tokenizer and tied output. Index only the input PLE."""
from pathlib import Path
import os,sys,struct,shutil,json,subprocess
import numpy as np
from compact import N,PIN,START,parse,sha,decode_mask,encode_mask
ROW=6160
TABLE='per_layer_token_embd.weight'
KEY=b'gemma4.ple_index.v1'


def header(source):
    if sha(source)!=PIN: raise ValueError('Wrong source GGUF')
    with open(source,'rb') as f:
        h=f.read(START)
    return h,parse(h)


def select(fields,tag):
    if tag.startswith('mix'):
        from mixed import select_mixed
        return select_mixed(fields,int(tag[3:])*1024)
    counts=np.load('work/train.npz')
    w=[v.decode().replace('▁',' ') for v in fields['tokens'][-1]]
    types=np.frombuffer(fields['token_type'][-1],'<i4')
    n=int(tag[3:])*1024
    freq=counts['wiki']+4*counts['ewt']
    family={}
    for i in np.flatnonzero(freq):
        k=w[i].strip().casefold()
        family[k]=family.get(k,0)+int(freq[i])
    prior=np.array([0.24*np.log1p(family.get(x.strip().casefold(),0)) if len(x.strip())>1 else 0
                    for x in w])
    ascii=np.array([x.isascii() for x in w])
    risk=freq+ascii*(1/(1+np.arange(N)/30000.)+prior)
    fixed=(np.arange(N)<512)|(types!=1)
    ids=np.lexsort((np.arange(N),-risk,~fixed))
    chosen=np.zeros(N,bool)
    chosen[ids[:n]]=True
    return chosen


def build(source,meta,mask,dest,shared=bytes(ROW)):
    h,(_,tt,end)=meta
    assert mask.shape==(N,) and mask.dtype==bool and mask[:512].all()
    k=int(mask.sum())
    assert 0<k<N
    # A last zero row plus an optional padding row for 32-byte alignment.
    nr=k+2-k%2
    routes=np.full(N,k,'<u4')
    routes[mask]=np.arange(k,dtype='<u4')
    arr=struct.pack('<Q',len(KEY))+KEY+struct.pack('<IIQ',9,0,routes.nbytes)+routes.tobytes()
    cut=min(p-12-len(name.encode()) for name,(p,*_) in tt.items())
    raw=bytearray(h[:end])
    struct.pack_into('<Q',raw,16,57)
    lo=tt[TABLE][3]
    shrink=ROW*(N-nr)
    offsets={}
    for name,(p,shape,q,off) in tt.items():
        offsets[name]=off-(shrink if off>lo else 0)
        if name==TABLE:
            assert shape==(8960,N) and q==13
            struct.pack_into('<Q',raw,p+8,nr)
        struct.pack_into('<Q',raw,p+len(shape)*8+4,offsets[name])
    raw[cut:cut]=arr
    raw+=bytes(-len(raw)%32)
    expected=len(raw)+source.stat().st_size-START-shrink
    if source.resolve()==dest.resolve():raise ValueError('Cannot replace source')
    temp=dest.with_suffix('.partial')
    with source.open('rb') as src,temp.open('wb') as dst:
        dst.write(raw)
        src.seek(START)
        dst.write(src.read(lo))
        assert dst.tell()==len(raw)+lo
        for i in range(0,N,2048):
            chosen=mask[i:i+2048]
            if chosen.any():
                block=np.frombuffer(src.read(2048*ROW),np.uint8).reshape(2048,ROW)
                dst.write(block[chosen].tobytes())
            else:
                src.seek(2048*ROW,1)
        assert len(shared)==ROW
        dst.write(shared)
        dst.write(bytes((nr-k-1)*ROW))
        assert dst.tell()==len(raw)+lo+nr*ROW
        shutil.copyfileobj(src,dst,4<<20)
        assert dst.tell()==expected
    temp.replace(dest)
    hi=len(raw)+lo+nr*ROW
    tail=sorted((len(raw)+offsets[n],q) for n,(_,_,q,_) in tt.items() if offsets[n]>lo)
    assert tail[0][0]==hi
    with dest.with_suffix('.layout').open('w') as f:
        print(len(raw)+lo,hi,file=f)
        for (a,q),(b,_) in zip(tail,tail[1:]+[(expected,None)]):
            print(q,a,b-a,file=f)
    return dict(ids=N,distinct_retained=k,rows=nr,bytes=expected,header=len(raw),sha256=sha(dest))


def run(tags):
    src=Path(os.environ['BASE'])/'Q4_0.gguf'
    data=header(src)
    for tag in tags:
        mask=select(data[1][0],tag)
        path=Path('work/'+tag+'.gguf')
        info=build(src,data,mask,path)
        print(tag,info,flush=True)
        Path('recipes').mkdir(exist_ok=True)
        Path('recipes/'+tag+'.json').write_text(json.dumps(dict(tag=tag,file=info,
            ple_lsb_base64=encode_mask(mask)),indent=2)+'\n')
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
        src,config,dest=map(Path,sys.argv[1:])
        if dest.exists(): raise FileExistsError(dest)
        cfg=json.loads(config.read_text())
        info=build(src,header(src),decode_mask(cfg['ple_lsb_base64']),dest)
        if info!=cfg['file']:raise ValueError('Output mismatch')
        print(json.dumps(info,indent=2))
