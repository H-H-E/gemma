"""One cold-miss repair. This is an in-sample replay, never an independent benchmark."""
from pathlib import Path
import csv,os,sys,json,base64,re,subprocess
import numpy as np
from compact import decode_mask,encode_mask
from ple import build,header
from inputs import ROOT,BANK
assert BANK
tag='reserved_plus'
if len(sys.argv)==1:
    src=Path(os.environ['BASE'])/'Q4_0.gguf'
    original=json.loads(Path('recipes/reserved.json').read_text())
    keep=decode_mask(original['ple_lsb_base64'])
    # Use only the runtime's first missing token on each refused chat. Ignore timings.
    misses=[(int(j),int(t)) for t,j in re.findall(r'out-of-bank id (\d+) at request (\d+) ',
                                                 Path('logs/bank-reserved.log').read_text())]
    assert all(not keep[t] for j,t in misses)
    keep[[t for j,t in misses]]=True
    info=build(src,header(src),keep,Path('work/reserved_plus.gguf'))
    cfg=dict(tag=tag,file=info,ple_lsb_base64=encode_mask(keep),misses=misses)
    Path('recipes/reserved_plus.json').write_text(json.dumps(cfg,indent=2)+'\n')
    Path('work/reserved_plus.guard').write_bytes(np.packbits(keep,bitorder='little').tobytes())
    print(info)
else:
    folder=ROOT/'replay'
    def chat(p):
        with p.open() as f:return list(csv.DictReader(f))
    a=chat(ROOT/'base.chat.csv')
    b=chat(folder/(tag+'.chat.csv'))
    assert len(a)==len(b)==24
    same=sum((x['hex'],x['finished'])==(y['hex'],y['finished']) for x,y in zip(a,b))
    eq=(ROOT/'base.loss.csv').read_bytes()==(folder/(tag+'.loss.csv')).read_bytes()
    stats=dict(conditions='In-sample replay after adding missing chat rows. No generalization inference.',
               original_rows=9468,exact_rows=int(decode_mask(json.loads(Path('recipes/reserved_plus.json').read_text())['ple_lsb_base64']).sum()),
               package_bytes=Path('work/reserved_plus.e2c').stat().st_size+32768,
               identical_loss_log=eq,identical_chat_bytes_and_stops=same,
               refused_chat=sum('out-of-bank id' in l and 'request -' not in l for l in Path('logs/replay.log').read_text().splitlines()))
    (folder/'results.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
