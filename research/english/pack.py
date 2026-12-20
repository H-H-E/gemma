"""Repack and byte-check the English lexical variant from the pinned E2M and GGUF."""
import csv,hashlib,json,os,struct,sys,time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['GEMMA_STACK']).expanduser().resolve()
MAGIC=b'E2EN0001'
HEADER=struct.Struct('<8s7Q')
N=262144
SAFE='580837cacfb36d1edf4930a8e707c699aa590fcd84923ac3ead09eb945eb4506'
SOURCE='31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132'
EXPECTED='bf4e39549581b51ed76957819c360e25cdf9b2a5a6ded5be680e5b33bec289bb'
PREFIX=72624704
PLE=1300862816
FIRST=1057
TIED=214412347
ORIGIN=1658160128
BASE_BYTES=2582009317
RAW_BYTES=3041378400

def check(cond,msg):
    if not cond:
        raise ValueError(msg)

def exact(f,n):
    buf=f.read(n)
    check(len(buf)==n,'truncated input')
    return buf

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def spans(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    return [(int(i),int(j)) for i,j in edges]

def chunks(f,n):
    while n:
        m=min(n,4<<20)
        yield exact(f,m)
        n-=m

def pieces(k,keep):
    count=int(keep.sum())
    offsets=np.r_[0,np.cumsum((35-k.astype('i8'))*176)]
    check(offsets[-1]==PLE,'incorrect plan')
    runs=spans(keep)
    ple_n=int(((35-k[keep].astype('i8'))*176).sum())
    suffix=BASE_BYTES-PREFIX-PLE-FIRST-TIED
    yield HEADER.pack(MAGIC,N,count,PREFIX,ple_n,FIRST,count*864,suffix)
    yield k.tobytes()
    yield np.packbits(keep,bitorder='little').tobytes()
    with (ROOT/'safe.e2m').open('rb') as m,(ROOT/'Q4_0.gguf').open('rb') as src:
        yield from chunks(m,PREFIX)
        for i,j in runs:
            m.seek(PREFIX+int(offsets[i]))
            yield from chunks(m,int(offsets[j]-offsets[i]))
        m.seek(PREFIX+PLE)
        yield exact(m,FIRST)
        read=0
        for _ in range(55):
            tag,n,stored=struct.unpack('<III',exact(m,12))
            check(tag==12,'wrong tied frame')
            m.seek(stored,1)
            read+=n
        check(read==N*864 and m.tell()==PREFIX+PLE+FIRST+TIED,'wrong tied size')
        for i,j in runs:
            src.seek(ORIGIN+i*864)
            yield from chunks(src,(j-i)*864)
        yield from chunks(m,suffix)

def build(dest):
    start=time.monotonic()
    check(sha(ROOT/'safe.e2m')==SAFE and sha(ROOT/'Q4_0.gguf')==SOURCE,'source mismatch')
    with np.load(HERE/'masks.npz') as p:
        k=p['k']
        keep=p['lexical']
    check(k.shape==keep.shape==(N,) and keep.dtype==np.bool_ and k.dtype==np.uint8,'index')
    with (HERE/'policies.csv').open() as file:
        plan=next(r for r in csv.DictReader(file) if r['tag']=='lexical')
    check(int(keep.sum())==int(plan['kept'])==141373,'wrong policy')
    with dest.open('xb') as w:
        for data in pieces(k,keep):
            w.write(data)
    n=dest.stat().st_size
    check(n==int(plan['size'])==1870060794,'unexpected total bytes')
    packed=time.monotonic()
    h=hashlib.sha256()
    with dest.open('rb') as r:
        for raw in pieces(k,keep):
            buf=exact(r,len(raw))
            check(buf==raw,'readback mismatch')
            h.update(buf)
        check(r.read(1)==b'','extra output')
    check(h.hexdigest()==EXPECTED,'file differs from reference export')
    result=dict(policy='lexical',bytes=n,sha256=h.hexdigest(),verified_bytes=n,
                original_bytes=RAW_BYTES,source_gguf_sha256=SOURCE,safe_bytes=BASE_BYTES,
                safe_e2m_sha256=SAFE,retained_rows=int(keep.sum()),omitted_rows=int((~keep).sum()),
                retained_ple_bytes=int(((35-k[keep].astype('i8'))*176).sum()),
                retained_tied_bytes=int(keep.sum())*864,
                smaller_than_source_pct=100*(1-n/RAW_BYTES),smaller_than_safe_pct=100*(1-n/BASE_BYTES),
                input_check_and_pack_s=packed-start,readback_s=time.monotonic()-packed)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    build(Path(sys.argv[1]))
