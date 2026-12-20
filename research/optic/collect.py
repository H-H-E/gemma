"""Freeze predictions, then score separately. No source benchmark text is bundled."""
from common import *
import shutil,sys
MODELS='ref bridge optic tiered frequency restore spread small micro'.split()
D=Path('results/raw')
def freeze():
    D.mkdir(parents=True,exist_ok=True)
    assert digest('tasks/test.tsv')=='b01de46a5fd0a4defaa49876191a8da8d8944d1838a0a65e3b8d671188110386'
    q=read('tasks/test.tsv')
    for name in MODELS:
        for ext,n in [('mcq',160),('time',1),('mcq.time',1),('loss',495),('chat',32)]:
            f=Path('work')/f'{name}.{ext}.csv'
            assert len(read(f))==n, f
            shutil.copyfile(f,D/f.name)
    save([{'doc':i,'task':r['task'],'id':r['id'],'gold':r['gold']} for i,r in enumerate(q)],'results/labels.csv')
    Path('results/raw.sha256').write_text(''.join(f"{digest(f)}  {f}\n" for f in sorted(D.glob('*.csv'))))
if __name__=='__main__':freeze()
