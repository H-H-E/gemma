"""Materialize a predeclared suite. Only prompts and passage text go to the runner."""
import os,csv
from pathlib import Path
BANK=bool(os.environ.get('BANK'))
CONFIRM=bool(os.environ.get('CONFIRM'))
SUITE=Path('bank' if BANK else 'confirm' if CONFIRM else 'hold')
ROOT=Path('results/bank' if BANK else 'results/confirm' if CONFIRM else 'results')

def read(name):
    if BANK and name=='chat':
        questions=read('prompts')
        values={r['id']:r['gold'] for r in read('gold')}
        assert len(questions)==len(values)==24
        return [dict(q,gold=values[q['id']]) for q in questions]
    with open(SUITE/(name+'.tsv'), encoding='utf-8') as f:
        return list(csv.DictReader(f,delimiter='\t'))

def texts():
    from data import pud
    return read('texts') + [dict(category='pud',id=f'pud{i}',text=t)
                            for i,t in enumerate(pud('test')) if i%25==(20 if BANK else 5 if CONFIRM else 12)]

def lengths():
    with open(ROOT/'lengths.csv') as f:return list(csv.DictReader(f))

if __name__=='__main__':
    docs=texts()
    assert len(docs)==88
    ROOT.mkdir(parents=True,exist_ok=True)
    for name,rows,key in [('text',docs,'text'),('prompts',read('prompts' if BANK else 'chat'),'prompt')]:
        Path(f'work/{name}.txt').write_text(''.join(r[key]+'\n' for r in rows))
    with open(ROOT/'lengths.csv','w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['id','category','bytes'])
        for t in docs:writer.writerow([t['id'],t['category'],len(t['text'].encode('utf8'))])
