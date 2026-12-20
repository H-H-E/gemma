"""Build task-specific rows from inputs only, without reading answers or outputs."""
import os,json,hashlib
from pathlib import Path
import numpy as np
from compact import N,encode_mask,sha
from data import SRC,tok
from ple import header,select,build
from blocks import build as pack_blocks,policy
import base64,zlib
from inputs import BANK
assert BANK
source=SRC/'Q4_0.gguf'
meta=header(source)
fields=meta[1][0]
# Independent open option. Rank depends on training counts and vocabulary metadata only.
depth,pca=policy(fields,'pm_64_0')
assert pca
info=pack_blocks(source,meta,depth,Path('work/pm_64_0.gguf'),Path('work/pca.q5').read_bytes())
cfg=dict(tag='pm_64_0',file=info,depth_base64=base64.b64encode(zlib.compress(depth.tobytes(),9)).decode())
Path('recipes/pm_64_0.json').write_text(json.dumps(cfg,indent=2)+'\n')
print(info,flush=True)

# The restricted option has a different information budget.
inputs=[Path('work/text.txt'),Path('work/prompts.txt')]
docs=inputs[0].read_text().splitlines()
prompts=inputs[1].read_text().splitlines()
assert len(docs)==88 and len(prompts)==24
prompts.append('What are the main causes of the seasons on Earth? Explain your answer in detail.')
# Inputs and isolated words, including unprefixed forms of proper names.
forms=sorted({x for v in docs+prompts for x in v.split()}|
             {x.strip(".,!?()[]:;'\"") for v in docs+prompts for x in v.split()}-{''})
seq,ok=tok(source,docs+prompts+['user','model','<|turn>','<turn|>']+forms,'bank')
assert ok.all()
keep=select(fields,'hot8')
reserve=keep.sum()
seen=np.unique(np.concatenate(seq))
keep[seen]=True
if keep.sum()%2:keep[np.flatnonzero(~keep)[0]]=True
tag='reserved'
dest=Path('work/reserved.gguf')
info=build(source,meta,keep,dest)
config=dict(tag=tag,file=info,ple_lsb_base64=encode_mask(keep),
            input_hashes={x.name:sha(x) for x in inputs},frequency_reserve=int(reserve),
            observed_including_variants=len(seen))
Path('recipes/reserved.json').write_text(json.dumps(config,indent=2)+'\n')
Path('work/reserved.guard').write_bytes(np.packbits(keep,bitorder='little').tobytes())
print(info,flush=True)
