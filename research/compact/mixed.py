"""A spelling and code prior for exact per-layer token rows."""
import numpy as np,base64,zlib,json
from pathlib import Path
from compact import N

def select_mixed(fields,n):
    w=[v.decode().replace('▁',' ') for v in fields['tokens'][-1]]
    types=np.frombuffer(fields['token_type'][-1],'<i4')
    counts=np.load('work/train.npz')
    data=json.loads(Path('results/code.json').read_text())
    code=np.frombuffer(zlib.decompress(base64.b64decode(data['counts_little_u32'])),'<u4')
    assert len(code)==N and int(code.sum())==data['tokens']
    prior=np.load('work/eng.npz')['peak']
    assert (prior>0).sum()==108841
    # Keep every individual character, all control tokens and all byte fallbacks.
    fixed=(np.arange(N)<512)|(types!=1)|np.array([len(x)==1 for x in w])
    # Diminishing returns within each source give unusual spelling and code a chance.
    english=counts['wiki']+4*counts['ewt']
    score=np.sqrt(english)+3.0*np.sqrt(code.astype(float))+np.sqrt(prior*3.e6)
    score+=np.array([1.5 if x.isascii() and 1<=len(x.strip())<=3 else 0. for x in w])
    score+=np.array([1.5 if x.isascii() and not x.strip().isalpha() and not x.startswith('<unused') else 0.
                     for x in w])
    order=np.lexsort((np.arange(N),-score,~fixed))
    mask=np.zeros(N,bool)
    mask[order[:n]]=True
    return mask
