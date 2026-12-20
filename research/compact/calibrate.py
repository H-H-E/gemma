"""Technical prose and syntax prior. Only a named list of CPython sources is read."""
from pathlib import Path
import sysconfig,hashlib,json,os,numpy as np,base64,zlib
from data import tok,SRC
from compact import N

FILES='''argparse ast base64 bisect calendar cmd code codecs collections/__init__ configparser
contextlib copy csv dataclasses datetime decimal difflib dis doctest enum fileinput fnmatch fractions
functools glob graphlib heapq inspect itertools json/__init__ json/decoder json/encoder keyword
numbers operator os pathlib pprint random re/__init__ shutil statistics string tempfile textwrap timeit
token tokenize traceback types typing unittest/case warnings weakref zipfile/__init__'''.split()
if __name__=='__main__':
    src=Path(os.environ.get('PYTHON_LIB',sysconfig.get_path('stdlib')))
    hashes={}
    docs=[]
    for name in FILES:
        if name=='itertools':continue
        p=src/(name+'.py')
        b=p.read_bytes()
        hashes[name]=hashlib.sha256(b).hexdigest()
        docs.extend(t for t in b.decode('utf-8').splitlines() if t.strip())
    print(len(docs))
    ids,ok=tok(SRC/'Q4_0.gguf',docs,'python')
    assert ok.all()
    freq=np.bincount(np.concatenate(ids),minlength=N)
    print(int(freq.sum()),int((freq>0).sum()))
    payload=dict(sources=hashes,lines=len(docs),tokens=int(freq.sum()),
                 counts_little_u32=base64.b64encode(zlib.compress(freq.astype('<u4').tobytes(),9)).decode())
    Path('work/code.json').write_text(json.dumps(payload,indent=2)+'\n')
