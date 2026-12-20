"""Use exactly the existing whole-row mask and omit all unused addresses."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from pack import *
tier=json.loads(Path('recipes/tiered.json').read_text())
keep=json.loads(Path('recipes/restore.json').read_text())
mask=array(keep['masks'])
assert np.isin(mask,[0,FULL]).all()
hot=mask>0;n=int(hot.sum())
DIC=Path('work/tier_dictionary.bin')
assert digest(DIC)==tier['learned_sha256'] and n==22538
assert digest(SRC)=='31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132'
out=Path('work/tier_restore.ople')
k=6160*681+170*704
with DIC.open('rb') as f:
    weights=f.read(k)
    base=np.fromfile(f,'u1',N*136).reshape(N,136)
    top=np.fromfile(f,'<u4',110411)
    extras=np.fromfile(f,'u1',110411*34).reshape(-1,34)
    assert not f.read()
cold=~hot[top]
table=np.memmap(SRC,'u1',mode='r',offset=43352064,shape=(N,6160))
with out.open('wb') as o:
    o.write(struct.pack('<8s6I',b'OPLE0003',N,8960,170,4,n,int(cold.sum())))
    o.write(weights)
    np.flatnonzero(hot).astype('<u4').tofile(o)
    base[~hot].tofile(o)
    top[cold].tofile(o)
    extras[cold].tofile(o)
    for grp in np.array_split(np.flatnonzero(hot),24):table[grp].tofile(o)
size=bodybytes()+out.stat().st_size
assert size==1253980567+32+k+n*6164+(N-n)*136+cold.sum()*38<=CUTOFF
rec=dict(tag='tier_restore',mask_recipe='restore',weights='tiered',ids=n,active_extra=int(cold.sum()),
         body=1253980567,sidecar=out.stat().st_size,bytes=size,saving_pct=100*(1-size/ORIG),
         sha256=digest(out),omitted_address_and_mask_bytes=int(136*n+38*(~cold).sum()+8*n))
p=Path('third/model.json')
if p.exists() and '--refit' not in sys.argv:assert json.loads(p.read_text())==rec
else:p.write_text(json.dumps(rec,indent=2)+'\n')
print(rec)
