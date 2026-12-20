"""Pinned 12B header-only feasibility check. No 12B weight evaluation."""
from pathlib import Path
from collections import Counter
from math import prod
import hashlib,struct,subprocess,json
rev='fc034cfff751157913579611efad8462ac1be606'
url=f'https://huggingface.co/unsloth/gemma-4-12B-it-GGUF/resolve/{rev}/gemma-4-12b-it-Q4_0.gguf'
path=Path('work/12b.prefix')
if not path.exists():
    path.parent.mkdir(exist_ok=True)
    subprocess.run(['curl','--max-time','120','--max-filesize','16777216','-fsSL','-D','work/12b.hdr','-r','0-16777215',url,'-o',path],check=True)
size=6738475840
assert b'content-range: bytes 0-16777215/6738475840' in Path('work/12b.hdr').read_bytes().lower()
b=path.read_bytes()
sha=hashlib.sha256(b).hexdigest()
assert sha=='4a1cd2391e6f620abda01ca875ea1b1755c14818eb11308cd34ebbd23f6ce9a4'
i=0
def pull(fmt):
    global i
    v=struct.unpack_from('<'+fmt,b,i);i+=struct.calcsize('<'+fmt)
    return v[0] if len(v)==1 else v
def string():
    global i
    n=pull('Q')
    i+=n
    return b[i-n:i]
magic,ver,nt,nk=pull('4sIQQ')
assert (magic,ver,nt,nk)==(b'GGUF',3,667,58)
for _ in range(nk):
    key=string()
    ty=pull('I');count=1
    if ty==9:ty,count=pull('IQ')
    if ty==8:
        for j in range(count):string()
    else:i+=count*{4:4,5:4,6:4,7:1,10:8,11:8,12:8}[ty]
t={}
for _ in range(nt):
    name=string().decode()
    shape=tuple(pull('Q') for k in range(pull('I')))
    ty,off=pull('IQ')
    t[name]=(shape,ty,off)
start=i+(-i)%32
assert start==15824192 and not any('per_layer_token' in name for name in t)
ordered=sorted((off,name) for name,(_,_,off) in t.items())
nb={k:stop-o for (o,k),(stop,_) in zip(ordered,ordered[1:]+[(size-start,None)])}
assert sum(nb.values())+start==size
parts=Counter();bytes_total=weights=0
for j in range(48):
    for k in ('gate','up','down'):
        name=f'blk.{j}.ffn_{k}.weight'
        shape,ty,_=t[name]
        assert shape==((15360,3840) if k=='down' else (3840,15360))
        assert nb[name]==prod(shape)//32*{2:18,3:20}[ty]
        parts[k+{2:'_Q4_0',3:'_Q4_1'}[ty]]+=1
        weights+=prod(shape);bytes_total+=nb[name]
assert t['token_embd.weight'][:2]==((3840,262144),12)
rows=[]
for pct in [5,10,15,20,30,50]:
    removed=15360*pct//100
    assert removed%256==0
    saved=bytes_total*removed//15360
    rows.append(dict(pruned_pct=pct,removed_channels_per_layer=removed,remaining_channels=15360-removed,
                     tensor_bytes_saved=saved,remaining_bytes_if_constant_overhead=size-saved,
                     total_pct=round(100*saved/size,6)))
out=dict(status='metadata only',source=url,total_file_bytes=size,prefix_sha256=sha,gguf_header_bytes=start,
         tensors=nt,per_layer_table=False,token_embd_bytes=nb['token_embd.weight'],
         mlp_weights=weights,mlp_tensor_bytes=bytes_total,types=parts,estimates=rows)
print(json.dumps(out,indent=2))
Path('results/architecture12b.json').write_text(json.dumps(out,indent=2)+'\n')
