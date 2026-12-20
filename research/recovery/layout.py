"""Emit layout for the optional codec/full.py comparison of original vs adaptive."""
from compact import START
from ple import header
from common import *
_,(_,tt,_)=header(SRC)
ordered=sorted([(v[-1]+START,k) for k,v in tt.items()])
tensors={}
for (off,k),(n,_) in zip(ordered,ordered[1:]+[(REF,None)]):
    p,shape,t,_=tt[k]
    length=int(4*np.prod(shape)) if t==0 else n-off
    tensors[k]=[p,shape,t,off,length]
assert tensors['per_layer_token_embd.weight'][-1]==N*6160
Path('work/source-meta.json').write_text(json.dumps({'tensors':tensors})+'\n')
