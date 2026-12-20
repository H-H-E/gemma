"""Allocate the exact-row budget without seeing a single development or blind input."""
from common import *
from ple import header
from blocks import build
import subprocess,sys,time

def allocate(fields):
    base=oldmask()
    core,code,english,freq=corpus()
    synth=np.load('work/synth.npy')
    idx=np.arange(N)
    rows=read('results/impact.csv')
    ids=np.array([int(x['id']) for x in rows])
    kl=np.array([float(x['kl_nats']) for x in rows])
    assert len(ids)==6144 and len(set(ids))==6144 and not base[ids].any()
    assert np.array_equal(ids,np.loadtxt('work/shortlist.txt',dtype=int))
    K=36512
    for tag,bonus in [('freq',ids),('impact',ids[np.argsort(-kl,kind='stable')])]:
        m=base.copy()
        m[bonus[:K-base.sum()]]=True
        yield tag,m
    words=[x.decode().replace('▁',' ') for x in fields['tokens'][-1]]
    types=np.frombuffer(fields['token_type'][-1],'<i4')
    fixed=(idx<512)|(types!=1)
    # Exact common fragments and one Unicode character up through Latin Extended-B.
    fixed |= np.array([len(x)==1 and ord(x)<=0x24f for x in words])
    # Reward observed language and spelling diversity without hard-coding every
    # single character from the 262K tokenizer. Protect the synthetic examples.
    short=np.array([x.isascii() and len(x.strip())<=3 for x in words])
    prior=freq+0.9*short+4*np.minimum(np.sqrt(synth),4)
    mult=np.ones(N)
    mult[ids]=np.clip(((kl+.20)/(.20+np.median(kl)))**.35,.70,1.8)
    for tag,k,score in [('lean',18432,prior*mult),('adaptive',K,prior*mult),('prior',K,prior)]:
        order=np.lexsort((idx,-score,~fixed))
        m=np.zeros(N,bool);m[order[:k]]=True
        assert m[fixed].all()
        yield tag,m

    # The underrepresented scripts include combining marks and whitespace-prefixed
    # single letters. Prioritize short fragments across scripts by tokenizer rank,
    # extending protection beyond the Latin blocks without any held-out lexicon.
    ids2=np.array([len(x.strip()) for x in words])
    other=np.array([not x.isascii() for x in words])
    single=(ids2==1)&other
    early=np.array([len(x.strip())==1 and ord(x.strip())<0x2000 for x in words])
    valued=prior*mult + 10.*other*(ids2<=3)/(1+idx/20000.) + 3.7*single
    protected=fixed|early
    order=np.lexsort((idx,-valued,~protected))
    m=np.zeros(N,bool);m[order[:K]]=True
    yield 'script',m

def make(tag,mask,meta):
    start=time.monotonic()
    depth=mask.astype('u1')*35
    path=Path('work/'+tag+'.gguf')
    out=path.with_suffix('.e2c')
    code=Path('work/pca.q5')
    recipe=Path('recipes/'+tag+'.json')
    info=build(SRC,meta,depth,path,code.read_bytes())
    cfg=dict(tag=tag,file=info,depth_base64=base64.b64encode(zlib.compress(depth.tobytes(),9)).decode())
    recipe.write_text(json.dumps(cfg,indent=2)+'\n')
    print(tag,int(mask.sum()),'built',round(time.monotonic()-start,2),flush=True)
    with open('logs/audit_'+tag,'w') as audit:
        subprocess.run([sys.executable,str(CP/'independent_blocks.py'),tag,'--model',str(path),'--recipe',str(recipe),'--codes',str(code)],stdout=audit,check=True)
    pack=CP/'work/distribute'
    temp=path.with_suffix('.e2c.partial')
    if temp.exists():temp.unlink()
    subprocess.run([str(pack),'pack',str(path),str(temp),str(path.with_suffix('.layout'))],check=True)
    subprocess.run([str(pack),'verify',str(temp),str(path)],check=True)
    assert temp.stat().st_size==1489526519+5984*(int(mask.sum())-31389)<=LIMIT
    cfg['package']=dict(bytes=temp.stat().st_size,sha256=digest(temp))
    recipe.write_text(json.dumps(cfg,indent=2)+'\n')
    temp.replace(out)
    if os.environ.get('KEEP_GGUF','')!=tag:path.unlink()
    print(tag,cfg['package'],'verified',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    meta=header(SRC)
    plans=dict(allocate(meta[1][0]))
    for tag in sys.argv[1:]:make(tag,plans[tag],meta)
