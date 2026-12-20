"""Build a native text GGUF by copying rows, without dequantization.
The reader deliberately accepts only the pinned source file.
"""
from pathlib import Path
import base64, hashlib, json, struct
import numpy as np

PIN = '31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132'
N = 262144
START = 15819776
TABLES = {'per_layer_token_embd.weight':6160, 'token_embd.weight':864}


def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def encode_mask(mask):
    return base64.b64encode(np.packbits(mask,bitorder='little')).decode()


def decode_mask(s):
    return np.unpackbits(np.frombuffer(base64.b64decode(s,validate=True),np.uint8),
                         bitorder='little').astype(bool)


def strings(b, p, n):
    out=[]
    for _ in range(n):
        k,=struct.unpack_from('<Q',b,p)
        p+=8
        out.append(b[p:p+k])
        p+=k
    return out,p


def parse(b):
    magic,version,nt,nk=struct.unpack_from('<4sIQQ',b)
    assert (magic,version,nt,nk)==(b'GGUF',3,601,56)
    fields={}
    p=24
    for _ in range(nk):
        (key,),p=strings(b,p,1)
        ty,=struct.unpack_from('<I',b,p)
        p+=4
        count=1
        arr=ty==9
        if arr:
            ty,count=struct.unpack_from('<IQ',b,p)
            p+=12
        start=p
        if ty==8:
            v,p=strings(b,p,count)
        else:
            p+=count*{4:4,5:4,6:4,7:1,10:8,11:8,12:8}[ty]
            v=b[start:p]
        if arr and key.startswith(b'tokenizer.ggml.'):
            fields[key.decode().split('.')[-1]]=(start-8,p,ty,v)
    tensors={}
    for _ in range(nt):
        (key,),p=strings(b,p,1)
        dim,=struct.unpack_from('<I',b,p)
        p+=4
        dims=struct.unpack_from('<'+'Q'*dim,b,p)
        q,off=struct.unpack_from('<IQ',b,p+8*dim)
        tensors[key.decode()]=(p,dims,q,off)
        p+=8*dim+12
    assert p+(-p)%32==START
    return fields,tensors,p


class Model:
    def __init__(self,path):
        self.path=Path(path)
        if sha(self.path)!=PIN:
            raise ValueError('Incorrect source GGUF, see README for the pinned file')
        with self.path.open('rb') as f:
            self.head=f.read(START)
        self.fields,self.tt,self.end=parse(self.head)
        self.tokens=self.fields['tokens'][-1]
        self.types=np.frombuffer(self.fields['token_type'][-1],'<i4')
        self.merges=self.fields['merges'][-1]
        assert len(self.tokens)==len(self.types)==N
        vocab={word:i for i,word in enumerate(self.tokens)}
        assert len(vocab)==N
        self.edges=np.full((len(self.merges),3),-1,np.int32)
        for i,pair in enumerate(self.merges):
            j=pair.find(b' ',1)
            if j<1: continue
            a,b=pair[:j],pair[j+1:]
            self.edges[i]=vocab.get(a,-1),vocab.get(b,-1),vocab.get(a+b,-1)
        self.valid=(self.edges>=0).all(axis=1)

    def build(self,mask,path,preview=False):
        """preview creates a sparse tokenizer-only file. Never ship it."""
        assert mask.shape==(N,) and mask.dtype==bool and mask[:512].all()
        idx=np.flatnonzero(mask)
        assert not len(idx)%2
        edge_ids=np.flatnonzero(self.valid & mask[self.edges].all(axis=1))
        head=bytearray(self.head[:self.end])
        spans=sorted((off,off+N*width,name,width)
                     for name,width in TABLES.items() for off in [self.tt[name][3]])
        offsets={}
        for name,(p,shape,q,off) in self.tt.items():
            old=sum(w*(N-len(idx)) for a,b,k,w in spans if off>=b)
            offsets[name]=off-old
            struct.pack_into('<Q',head,p+8*len(shape)+4,off-old)
            if name in TABLES:
                assert len(shape)==2 and shape[1]==N
                struct.pack_into('<Q',head,p+8,len(idx))
        for key,(p,end,ty,val) in reversed(list(self.fields.items())):
            use=edge_ids if key=='merges' else idx
            if ty==8:
                payload=b''.join(struct.pack('<Q',len(val[i]))+val[i] for i in use)
            else:
                assert ty in (5,6)
                payload=np.frombuffer(val,'<u4')[use].tobytes()
            head[p:end]=struct.pack('<Q',len(use))+payload
        head+=bytes((-len(head))%32)
        size=len(head)+self.path.stat().st_size-START-(N-len(idx))*sum(TABLES.values())
        path=Path(path)
        if path.resolve()==self.path.resolve(): raise ValueError('Refusing to replace source')
        temp=path.with_suffix('.partial')
        with self.path.open('rb') as src,temp.open('wb') as dst:
            src.seek(START)
            dst.write(head)
            def copy_until(stop):
                while src.tell()<stop:
                    block=src.read(min(4<<20,stop-src.tell()))
                    if not block: raise EOFError
                    dst.write(block)
            if preview:
                dst.truncate(size)
            else:
                for a,b,name,width in spans:
                    copy_until(START+a)
                    assert dst.tell()==len(head)+offsets[name]
                    for i in range(0,N,2048):
                        chosen=mask[i:i+2048]
                        if chosen.any():
                            arr=np.frombuffer(src.read(2048*width),np.uint8).reshape(2048,width)
                            dst.write(arr[chosen].tobytes())
                        else:
                            src.seek(2048*width,1)
                    assert src.tell()==START+b
                copy_until(self.path.stat().st_size)
                assert dst.tell()==size
        temp.replace(path)
        info=dict(ids=len(idx),merges=len(edge_ids),bytes=size,header=len(head))
        if not preview:
            info['sha256']=sha(path)
            # Optional lossless transport codec. Keep the PLE span directly addressable.
            a,b,name,width=spans[0]
            lo=len(head)+offsets[name]
            hi=lo+width*len(idx)
            tail=sorted((len(head)+offsets[name],q) for name,(_,shape,q,off) in self.tt.items()
                        if len(head)+offsets[name]>=hi)
            assert tail[0][0]==hi
            with path.with_suffix('.layout').open('w') as f:
                print(lo,hi,file=f)
                for (start,q),(end,_) in zip(tail,tail[1:]+[(size,None)]):
                    print(q,start,end-start,file=f)
        return info


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('recipe',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    if args.output.exists(): ap.error('Choose an unused destination')
    config=json.loads(args.recipe.read_text())
    info=Model(args.source).build(decode_mask(config['mask_lsb_base64']),args.output)
    if info!=config['file']: raise ValueError('Rebuilt file does not match recipe')
    print(json.dumps(info,indent=2))
