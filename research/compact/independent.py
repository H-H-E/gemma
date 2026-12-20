"""One-pass, read-only audit of the vocabulary-trimmed Gemma 4 E2B IT GGUF.
No calls to the packer, tokenizer, model or numerical libraries. Linux, Python 3.10+.
"""
from pathlib import Path
from math import prod
import argparse
import base64
import hashlib
import json
import os
import struct

HERE=Path(__file__).resolve().parent
PIN='31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132'
N=262144
# GGML format number -> (slots, bytes) per quantization block.
FMT={0:(1,4),2:(32,18),3:(32,20),12:(256,144),13:(256,176),30:(1,2)}
SCALAR={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
TABLES={'per_layer_token_embd.weight':(8960,13),'token_embd.weight':(1536,12)}
CHUNK=4<<20

def need(test,reason):
    if not test:
        raise ValueError(reason)

class Reader:
    """Every byte contributes exactly once to the running file hash."""
    def __init__(self,file):
        self.f=file
        self.size=os.fstat(file.fileno()).st_size
        self.h=hashlib.sha256()
    def get(self,n):
        need(0<=n<=32<<20,'unexpected read size')
        b=self.f.read(n)
        need(len(b)==n,'truncated file')
        self.h.update(b)
        return b
    def unpack(self,fmt):
        fmt='<'+fmt
        return struct.unpack(fmt,self.get(struct.calcsize(fmt)))
    def string(self):
        return self.get(self.unpack('Q')[0])
    def align(self):
        n=-self.f.tell()%32
        need(self.get(n)==bytes(n),'nonzero padding')
    def header(self):
        magic,version,nt,nkv=self.unpack('4sIQQ')
        need((magic,version,nt,nkv)==(b'GGUF',3,601,56),'unexpected GGUF structure')
        self.meta={}
        for _ in range(nkv):
            k=self.string().decode()
            need(k not in self.meta,'duplicate '+k)
            typ=self.unpack('I')[0]
            t,n=self.unpack('IQ') if typ==9 else (typ,1)
            need(n<2000000,'unexpected array size')
            value=[self.string() for _ in range(n)] if t==8 else self.get(n*SCALAR[t])
            self.meta[k]=(typ,t,n,value)
        self.rows={}
        for _ in range(nt):
            k=self.string().decode()
            need(k not in self.rows,'duplicate '+k)
            ndim=self.unpack('I')[0]
            need(1<=ndim<=4,'invalid tensor dimensionality')
            dims=self.unpack('Q'*ndim)
            t,offset=self.unpack('IQ')
            slots,nb=FMT[t]
            need(min(dims)>0 and dims[0]%slots==0,'incomplete block '+k)
            self.rows[k]=(offset,t,dims,prod(dims)//slots*nb)
        self.align()
        self.start=self.f.tell()
        self.order=sorted(self.rows,key=lambda k:self.rows[k][0])
        self.slots=sum(prod(row[2]) for row in self.rows.values())
    def finish(self):
        need(self.f.tell()==self.size and not self.f.read(1),'unexpected trailing data')
        return self.h.hexdigest()

def check_vocab(a,b,kept):
    fields={'tokenizer.ggml.'+k for k in ['tokens','token_type','scores','merges']}
    need(a.keys()==b.keys() and fields<=a.keys(),'metadata key mismatch')
    for k in a.keys()-fields:
        need(a[k]==b[k],k+' changed')
        if k.endswith('_token_id') and a[k][0]==4:
            idx=struct.unpack('<I',a[k][3])[0]
            if idx<N:
                need(idx<len(kept) and kept[idx]==idx,'special ID moved '+k)
    for k,t in [('tokens',8),('token_type',5),('scores',6)]:
        key='tokenizer.ggml.'+k
        need(a[key][:3]==(9,t,N) and b[key][:3]==(9,t,len(kept)),'wrong array kind '+k)
        arr=a[key][3]
        want=[arr[j] for j in kept] if t==8 else b''.join(arr[4*j:4*j+4] for j in kept)
        need(want==b[key][3],'array not a row subset '+k)
    tk='tokenizer.ggml.tokens'
    need(len(set(a[tk][3]))==N,'nonunique original vocab')
    vocab=set(b[tk][3])
    need(len(vocab)==len(kept),'nonunique compact vocab')
    typ=a['tokenizer.ggml.token_type'][3]
    need(all(t[0]==1 or a[tk][3][j] in vocab for j,t in enumerate(struct.iter_unpack('<i',typ))),
         'a non-normal token was dropped')
    key='tokenizer.ggml.merges'
    need(a[key][:2]==b[key][:2]==(9,8),'merge array type')
    new=b[key][3]
    pos=0
    for pair in a[key][3]:
        # A leading space can belong to the left operand.
        if len(pair)<3 or b' ' not in pair[1:]:
            continue
        x,_,y=pair[1:].partition(b' ')
        x=pair[:1]+x
        if x in vocab and y in vocab and x+y in vocab:
            need(pos<len(new) and new[pos]==pair,'wrong merge list or rank')
            pos+=1
    need(pos==len(new),'unexpected extra merge')
    return dict(unchanged_metadata=len(a)-4,original_merges=a[key][2],merges=pos,
                token_bytes_types_scores_exact=True,all_non_normal_ids_retained=True)

def check(tag,source,path,recipe):
    cfg=json.loads(recipe.read_text())
    need(cfg['tag']==tag,'tag mismatch')
    raw=base64.b64decode(cfg['mask_lsb_base64'],validate=True)
    need(len(raw)*8==N,'mask length')
    kept=[i for i in range(N) if raw[i//8]&(1<<(i%8))]
    need(kept[:512]==list(range(512)),'first 512 not stable')
    expected=cfg['file']
    with source.open('rb') as f,path.open('rb') as g:
        a,b=Reader(f),Reader(g)
        a.header()
        b.header()
        v=check_vocab(a.meta,b.meta,kept)
        need(a.order==b.order,'different tensors or order')
        seen=set()
        other=0
        copied={}
        for name in a.order:
            offset,t,dims,nb=a.rows[name]
            offset2,t2,dims2,nb2=b.rows[name]
            need(f.tell()==a.start+offset and g.tell()==b.start+offset2,'offset '+name)
            need(t==t2,'quantization type '+name)
            if name in TABLES:
                width,kind=TABLES[name]
                need(dims==(width,N) and dims2==(width,len(kept)) and t==kind,'shape '+name)
                stride=nb//N
                per=max(1,CHUNK//stride)
                pos=0
                for i in range(0,N,per):
                    end=min(i+per,N)
                    chunk=memoryview(a.get((end-i)*stride))
                    begin=pos
                    while pos<len(kept) and kept[pos]<end:
                        pos+=1
                    small=memoryview(b.get((pos-begin)*stride))
                    for rank in range(begin,pos):
                        u=(kept[rank]-i)*stride
                        w=(rank-begin)*stride
                        need(chunk[u:u+stride]==small[w:w+stride],name+' row '+str(rank))
                need(pos==len(kept),'row count')
                copied[name]=dict(checked_rows=pos,row_bytes=stride,checked_bytes=nb2)
            else:
                need(dims==dims2 and nb==nb2,'changed shape '+name)
                for i in range(0,nb,CHUNK):
                    count=min(nb-i,CHUNK)
                    need(a.get(count)==b.get(count),'changed bytes '+name)
                seen.add(name)
                other+=nb
            a.align()
            b.align()
        original,compact=a.finish(),b.finish()
        need(original==PIN,'source hash')
        observed=dict(ids=len(kept),merges=v['merges'],bytes=b.size,header=b.start,sha256=compact)
        need(expected==observed,'recipe file mismatch')
        need(a.slots-b.slots==(N-len(kept))*(8960+1536),'slot accounting')
        savings=(N-len(kept))*(6160+864)
        need(a.size-b.size==savings+a.start-b.start,'byte accounting')
        return dict(tag=tag,status='pass',source_sha256=original,source_bytes=a.size,
                    source_slots=a.slots,retained_slots=b.slots,slots_removed=a.slots-b.slots,
                    file=observed,tables=copied,non_embedding_tensors=len(seen),
                    non_embedding_bytes_exact=other,embedding_bytes_saved=savings,
                    header_bytes_saved=a.start-b.start,bytes_saved=a.size-b.size,**v)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag')
    ap.add_argument('--source',type=Path,default=Path(os.environ.get('BASE',HERE.parents[2]/'stack'))/'Q4_0.gguf')
    ap.add_argument('--model',type=Path)
    ap.add_argument('--recipe',type=Path)
    args=ap.parse_args()
    tag=args.tag
    print(json.dumps(check(tag,args.source,args.model or HERE/'work'/(tag+'.gguf'),
                           args.recipe or HERE/'recipes'/(tag+'.json')),indent=2))

if __name__=='__main__':
    main()
