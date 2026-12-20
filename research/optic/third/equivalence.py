"""The compact exception layout must preserve every used number and address."""
from pathlib import Path
import hashlib,json,subprocess,struct
import numpy as np
def parse(f):
    return struct.unpack('<8s6I',f.read(32))
work=Path('work')
with open(work/'tier_restore.ople','rb') as f,open(work/'restore.ople','rb') as g,open(work/'tiered.ople','rb') as h:
    ma,N,D,G,S,n,k=parse(f)
    assert (ma,N,D,G,S,n,k)==(b'OPLE0003',262144,8960,170,4,22538,90722)
    assert parse(g)[4:]==(4,n,35*n)
    assert parse(h)[2:]==(D,G,4,24,840)
    L=(8960*(1+G*S)+G*1024)//256*176
    assert f.read(L)==h.read(L)
    hot=np.fromfile(f,'<u4',n)
    assert np.all(np.diff(hot.astype('i8'))>0)
    g.seek(40254512)
    prior=np.fromfile(g,[('id','<u4'),('mask','<u8')],n)
    assert np.array_equal(hot,prior['id']) and (prior['mask']==(1<<35)-1).all()
    active=np.ones(N,bool);active[hot]=False
    full=np.fromfile(h,'u1',136*N).reshape(N,136)
    assert f.read(136*(N-n))==full[active].tobytes()
    upper=np.fromfile(h,'<u4',110411)
    top=upper[active[upper]]
    assert len(top)==k and f.read(4*k)==top.tobytes()
    tail=np.fromfile(h,'u1',110411*34).reshape(-1,34)
    assert f.read(34*k)==tail[active[upper]].tobytes()
    for i in range(n):assert f.read(6160)==g.read(6160)
    assert not f.read() and not g.read()
rng=np.random.default_rng(44)
def emit(prog,tag,ids):
    return subprocess.check_output([work/prog,work/(tag+'.ople')],input=(' '.join(map(str,ids))+'\n').encode())
for tag,ids in [('restore',rng.choice(hot,128,replace=False)),('tiered',np.r_[rng.choice(top,64,replace=False),rng.choice(np.setdiff1d(np.flatnonzero(active),top),64,replace=False)])]:
    ok=emit('row_dump',tag,ids)
    assert len(ok)==128*8960*4 and emit('third_row_dump','tier_restore',ids)==ok
report=dict(whole_rows=n,base_rows=N-n,extra_rows=k,matched_runtime_rows=256,all_address_and_weight_bytes_equal=True)
Path('results/third/equivalence.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
