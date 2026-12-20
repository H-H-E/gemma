"""Compare the bank outputs and test the rejection of a real missing ID."""
import csv,hashlib,json,subprocess,os
from pathlib import Path
import numpy as np
from compact import decode_mask

base=Path('results/bank')
def read(tag,name):
    with open(base/(tag+'.'+name+'.csv')) as f:
        return list(csv.DictReader(f))
cfg=json.loads(Path('recipes/reserved.json').read_text())
guard=Path('work/reserved.guard').read_bytes()
assert len(guard)==32768
mask=np.unpackbits(np.frombuffer(guard,'u1'),bitorder='little').astype(bool)
assert np.array_equal(mask,decode_mask(cfg['ple_lsb_base64']))
a=read('base','loss')
b=read('reserved','loss')
assert len(a)==len(b)>0 and len({x['doc'] for x in a})==88
assert all(u['id']==v['id'] and u['pos']==v['pos'] and u['doc']==v['doc'] for u,v in zip(a,b))
assert all(mask[int(t['id'])] for t in a)
t=read('base','chat')
s=read('reserved','chat')
assert len(t)==len(s)==24
answer=sum(u['hex']==v['hex'] and u['finished']==v['finished'] for u,v in zip(t,s))
# This is an intentionally unsupported prompt. Never used in the task bank.
example='Antidisestablishmentarianism, electroencephalography and supercalifragilisticexpialidocious.'
test=subprocess.run(['bash','run.sh','work/reserved.e2c','1'],input=example.encode(),capture_output=True)
assert test.returncode==41 and not test.stdout and b'Input needs an omitted row' in test.stderr
data=dict(rows=int(mask.sum()),positions=len(a),exact_target_tokens=True,
          top_differences=sum(u['top']!=v['top'] for u,v in zip(a,b)),
          max_abs_nll_difference=max(abs(float(u['nll'])-float(v['nll'])) for u,v in zip(a,b)),
          identical_chat_bytes_and_stops=answer,guard_bytes=len(guard),
          package_bytes=len(guard)+Path('work/reserved.e2c').stat().st_size,
          control_prompt=example,rejection_status=test.returncode,
          refused_chat=sum('out-of-bank id' in l and 'request -' not in l for l in Path('logs/bank-reserved.log').read_text().splitlines()))
print(json.dumps(data,indent=2))
