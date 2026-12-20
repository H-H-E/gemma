"""Build the deployable OPLE sidecar. Repacking recipes needs no optimizer."""
from common import *
import sys,struct
FULL=(1<<35)-1
ORIG=2866684087
CUTOFF=ORIG//2
FIXED=40254512
HEADER=b'OPLE0001'
def bodybytes():
    p=Path('work/body.e2c')
    assert p.stat().st_size==1253980567 and digest(p)=='007f80427d78b91a6bf8b306324e14dd070ab821c3e15037ce94649d06c369d6'
    return p.stat().st_size
def array(string):
    return np.frombuffer(zlib.decompress(base64.b64decode(string)),'<u8')
def writemodel(tag,blocks,body,learned='work/dictionary.bin',record=True):
    ids=np.flatnonzero(blocks)
    assert len(blocks)==N and np.max(blocks)<=FULL and np.min(blocks)>=0
    raw=np.memmap(SRC,'u1',mode='r',offset=43352064,shape=(N,35,176))
    bits=(blocks[ids,None]>>np.arange(35,dtype='u8'))&1
    count=int(bits.sum())
    rows,layers=np.nonzero(bits)
    out=Path(f'work/{tag}.ople')
    with out.open('wb') as f:
        f.write(struct.pack('<8s6I',HEADER,N,8960,140,4,len(ids),count))
        with open(learned,'rb') as stream:f.write(stream.read())
        assert f.tell()==FIXED
        for j in ids:f.write(struct.pack('<IQ',j,blocks[j]))
        for start in range(0,len(rows),65536):
            sl=slice(start,start+65536)
            raw[ids[rows[sl]],layers[sl]].tofile(f)
    b=out.stat().st_size
    assert b==FIXED+12*len(ids)+176*count and b+body<=CUTOFF
    info=dict(tag=tag,body=body,fixed=FIXED,ids=int(len(ids)),full=int((blocks==FULL).sum()),blocks=count,sidecar=b,
              bytes=body+b,saving_pct=100*(1-(body+b)/ORIG),sha256=digest(out),learned_sha256=digest(learned))
    print(info,flush=True)
    path=Path(f'recipes/{tag}.json')
    if record:
        data={**info,'masks':base64.b64encode(zlib.compress(blocks.astype('<u8').tobytes(),9)).decode()}
        path.write_text(json.dumps(data,indent=2)+'\n')
    return info
if __name__=='__main__':
    body=bodybytes()
    assert digest(SRC)=='31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132'
    for tag in sys.argv[1:]:
        d=json.loads(Path(f'recipes/{tag}.json').read_text())
        assert digest('work/dictionary.bin')==d['learned_sha256']
        mask=array(d.pop('masks'))
        assert writemodel(tag,mask,body,record=False)==d
