"""Run the stock tokenizer on all development choices from frozen masks."""
from pathlib import Path
import csv,json
from compact import Model,decode_mask
from select_vocab import comparison
from data import SRC,tok,pud
import numpy as np

if __name__=='__main__':
    source=Model(SRC/'Q4_0.gguf')
    # Same 1,000 PUD texts as the previous storage pilot.
    texts=pud('test')
    ref,ok=tok(source.path,texts,'pud-base')
    assert ok.all() and len(ref)==1000
    report=[]
    for file in sorted(Path('work/masks').glob('*.json')):
        conf=json.loads(file.read_text())
        tag=conf['tag']
        mask=decode_mask(conf['mask_lsb_base64'])
        path=Path('work/pud-preview.gguf')
        info=source.build(mask,path,preview=True)
        seq,ok=tok(path,texts,tag+'-pud')
        comp=comparison(ref,seq,np.flatnonzero(mask),ok)
        print(tag,comp['same_ids'],comp['exact'],round(100*comp['expansion'],3),flush=True)
        report.append(dict(tag=tag,**info,**comp))
        path.unlink()
    with open('results/pud.csv','w') as f:
        w=csv.DictWriter(f,lineterminator='\n',fieldnames=report[0])
        w.writeheader()
        w.writerows(report)
