from pathlib import Path
import base64,csv,hashlib,json,os,zlib
import numpy as np
ROOT=Path(__file__).resolve().parent
CP=ROOT.parent/'compact'
BASE=Path(os.environ.get('BASE',CP/'work/base'))
SRC=BASE/'Q4_0.gguf'
N=262144
LIMIT=1520689200
REF=3041378400
def save(data,path):
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def read(path):
    p=Path(path)
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t' if p.suffix=='.tsv' else ','))
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def oldmask(tag='pu_12_0'):
    s=json.loads((CP/f'recipes/{tag}.json').read_text())
    return np.frombuffer(zlib.decompress(base64.b64decode(s['depth_base64'])),'u1')==35
def corpus():
    counts=np.load('work/train.npz')
    core=counts['wiki']+4*counts['ewt']
    h=json.loads((CP/'results/code.json').read_text())['counts_little_u32']
    code=np.frombuffer(zlib.decompress(base64.b64decode(h)),'<u4')
    english=np.load('work/eng.npz')['peak']
    # Weighted counts with diminishing returns. No dev or evaluation text.
    return core,code,english,np.sqrt(core)+2.5*np.sqrt(code.astype(float))+np.sqrt(english*3e6)
