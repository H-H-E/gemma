from common import *
from prepare import write
from data import pud
import sys

def controls():
    d=read('blind3/texts.tsv')
    q=read('blind3/prompts.tsv')
    assert len(d)==48 and len(q)==32
    existing=set()
    for p in ('synthetic/train.tsv','synthetic/dev.tsv','synthetic/train_chat.tsv','blind1/texts.tsv','blind2/texts.tsv','blind1/prompts.tsv','blind2/prompts.tsv',CP/'confirm/chat.tsv'):
        existing.update(x.get('text',x.get('prompt')).casefold().strip() for x in read(p))
    for r in d+q:
        s=r.get('text',r.get('prompt')).casefold().strip()
        assert s not in existing and s
        existing.add(s)
    extra=[dict(category='pud',id='pud-'+str(i),text=x) for i,x in enumerate(pud('test')) if i%25==2]
    assert len(extra)==40
    write('blind3',d+extra,q)
    p=Path('results/pud_lengths.json')
    lengths=json.loads(p.read_text())
    lengths['blind3']=[len(r['text'].encode()) for r in extra]
    p.write_text(json.dumps(lengths,indent=2)+'\n')
    print('No repeated test question or training sentence found.')
def freeze():
    paths=['FOLLOWUP.md','refine.py','followup.py','recipes/bridge.json','recipes/lean.json','results/control.json','blind3/prompts.tsv','blind3/gold.tsv','blind3/texts.tsv','results/pud_lengths.json','score_model.cpp','summarize.py']
    q=Path('results/bridge_lock.json')
    expected={p:digest(p) for p in paths}
    if not q.exists():q.write_text(json.dumps(expected,indent=2)+'\n')
    assert json.loads(q.read_text())==expected
    print('Follow-up lock',digest(q))
if __name__=='__main__':
    controls();freeze()
