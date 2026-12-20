"""Recompute scores and check published aggregates without a model or network access."""
import csv,hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
from compact import decode_mask,N
from trace import masks

if not __debug__:raise RuntimeError('Run without -O')
assert Path('hold/validate.py').exists()
for d in ['hold','confirm','bank']:
    subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=d,check=True)
for case in ['', 'confirm', 'bank']:
    p=Path('results')/case
    if not p.is_dir():continue
    files=['summary','scores','answers','paired','exposure','intervals']
    original={key:(p/(key+'.csv')).read_bytes() for key in files}
    env=os.environ.copy()
    env.pop('CONFIRM',None)
    env.pop('BANK',None)
    if case:env[case.upper()]='1'
    for cmd in ['score.py','trace.py','stats.py']:
        subprocess.run([sys.executable,cmd],env=env,check=True,capture_output=True)
    for key,data in original.items():
        assert (p/(key+'.csv')).read_bytes()==data,key
    records=list(csv.DictReader((p/'summary.csv').open()))
    for row in records:
        tag=row['tag']
        if tag=='base':continue
        cfg=json.loads(Path('recipes/'+tag+'.json').read_text())
        assert int(row['bytes'])==cfg['file']['bytes'] and tag==cfg['tag']
        if 'mask_lsb_base64' in cfg:
            mask=decode_mask(cfg['mask_lsb_base64'])
            assert len(mask)==N and mask.sum()==int(row['ids'])
        else:
            mask=masks(tag)
            assert len(mask)==N and mask.sum()==cfg['file']['distinct_retained']
            assert int(row['same_docs'])==88
    print(p, len(records),'models including original. Scores, responses, exposure and intervals reproduced.')
for p in Path('results').glob('*.audit.json'):
    a=json.loads(p.read_text())
    assert a['status']=='pass' and a['file']==json.loads(Path('recipes/'+a['tag']+'.json').read_text())['file']
for p in Path('results/transport').glob('*.json'):
    a=json.loads(p.read_text())
    assert a['byte_verified'] and a['e2c']<a['gguf']==json.loads(Path('recipes/'+a['tag']+'.json').read_text())['file']['bytes']
lock=json.loads(Path('results/locked.json').read_text())
digest=hashlib.sha256(Path('recipes/'+lock['tag']+'.json').read_bytes()).hexdigest()
assert digest==lock['recipe_sha256']
data=list(csv.DictReader(Path('results/summary.csv').open()))
passing=[r for r in data if r['tag'] in lock['candidates'] and r['tag']!='base' and r['pass_screen']=='1']
assert {r['tag'] for r in passing}==set(lock['passes'])
assert min(passing,key=lambda r:int(r['bytes']))['tag']==lock['tag']
print('Recipe sizes, screening decision and available audit records agree.')

bank=Path('results/bank')
if (bank/'replay/results.json').exists():
    def responses(name):
        return [(r['hex'],r['finished']) for r in csv.DictReader((bank/name).open())]
    raw=json.loads((bank/'replay/results.json').read_text())
    t=json.loads(Path('results/transport/reserved_plus.json').read_text())
    assert t['e2c']+32768==raw['package_bytes']
    first=responses('base.chat.csv')
    repeat=responses('replay/reserved_plus.chat.csv')
    assert len(first)==len(repeat)==24 and first==repeat
    assert (bank/'base.loss.csv').read_bytes()==(bank/'replay/reserved_plus.loss.csv').read_bytes()
    prior=json.loads(Path('recipes/reserved.json').read_text())
    replay=json.loads(Path('recipes/reserved_plus.json').read_text())
    added=np.flatnonzero(decode_mask(prior['ple_lsb_base64'])!=decode_mask(replay['ple_lsb_base64']))
    assert set(added)=={token for index,token in replay['misses']}
    print('Bank replay matches the original logged losses and 24 replies including stop flags.')
