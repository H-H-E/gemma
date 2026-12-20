"""Materialize the identical original compression control for the speed test."""
from common import *
import subprocess,shutil
target=Path('work/ref.e2c')
layout=target.with_suffix('.layout')
ex=json.loads((ROOT/'results/control.json').read_text())
if not target.exists():
    assert shutil.disk_usage('work').free>3100000000
    tt=json.loads(Path('work/source-meta.json').read_text())['tensors']
    a,n=tt['per_layer_token_embd.weight'][3:]
    assert (a,n)==(43352064,1614807040)
    after=sorted((x[3],x[2]) for x in tt.values() if x[3]>=a+n)
    with layout.open('w') as f:
        print(a,a+n,file=f)
        for (s,t),(e,_) in zip(after,after[1:]+[(REF,None)]):
            print(t,s,e-s,file=f)
    partial=target.with_suffix('.tmp')
    subprocess.run([CP/'work/distribute','pack',SRC,partial,layout],check=True)
    subprocess.run([CP/'work/distribute','verify',partial,SRC],check=True)
    partial.replace(target)
assert target.stat().st_size==ex['bytes'] and digest(target)==ex['sha256']
print('Verified original E2C',ex)
