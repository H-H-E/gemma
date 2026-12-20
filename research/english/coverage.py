"""Compare freezes using the original tokenization. A missing token fails its entire sentence."""
import csv,hashlib,json,os,subprocess
from pathlib import Path
import numpy as np

ROOT=Path(os.environ['GEMMA_STACK']).expanduser().resolve()
HERE=Path(__file__).resolve().parent

def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    lock=json.loads((ROOT/'data.lock').read_text())
    groups={}
    for code in 'en ar zh ru es ja fr de it hi ko pt'.split():
        f=ROOT/'corpus'/(code+'_pud.conllu')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==lock[f.name][0]
        lines=[l[9:].strip() for l in f.read_text().splitlines() if l.startswith('# text = ')]
        assert len(lines)==1000 and all(lines)
        groups['pud_'+code]=lines
    with (HERE/'examples.tsv').open(encoding='utf8') as f:
        for q in csv.DictReader(f,delimiter='\t'):
            groups.setdefault(q['group'],[]).append(q['text'])
    assert [len(x) for x in groups.values()]==[1000]*12+[17,20,20,20]
    blob=''.join(l+'\n' for docs in groups.values() for l in docs).encode()
    data=subprocess.run([HERE/'tokenize',ROOT/'Q4_0.gguf'],input=blob,stdout=subprocess.PIPE,check=True)
    lines=iter(data.stdout.splitlines())
    ids={g:[np.array(list(map(int,next(lines).split()))) for _ in docs] for g,docs in groups.items()}
    assert next(lines,None) is None
    assert sum(len(d) for g,docs in ids.items() if g.startswith('pud_') for d in docs)==350931
    assert sum(map(len,ids['pud_en']))==23389
    out=[]
    with np.load(HERE/'masks.npz') as masks:
        for tag in masks.files:
            if tag=='k':
                continue
            keep=masks[tag]
            for g,docs in ids.items():
                flat=np.concatenate(docs)
                assert flat.min()>=0 and flat.max()<len(keep)
                absent=np.unique(flat[~keep[flat]])
                missing=set(absent.tolist())
                retained=int(keep[flat].sum())
                intact=sum(bool(keep[v].all()) for v in docs)
                assert intact==sum(missing.isdisjoint(v.tolist()) for v in docs)
                out.append(dict(policy=tag,group=g if g!='diacritics' else 'diacritics_subset17',
                                texts=len(docs),positions=len(flat),kept=retained,complete=intact,
                                missing_ids=len(absent)))
    with (HERE/'coverage-rerun.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0])
        w.writeheader()
        w.writerows(out)

if __name__=='__main__':
    main()
