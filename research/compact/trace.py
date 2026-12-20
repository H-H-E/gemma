"""Aggregate risk before and after the first changed PLE input in every document."""
import csv,json,base64,zlib,sys
from pathlib import Path
import numpy as np
from compact import decode_mask
from inputs import ROOT

def masks(tag):
    cfg=json.loads(Path('recipes/'+tag+'.json').read_text())
    if 'ple_lsb_base64' in cfg:
        return decode_mask(cfg['ple_lsb_base64'])
    if 'depth_base64' in cfg:
        return np.frombuffer(zlib.decompress(base64.b64decode(cfg['depth_base64'])),'u1')==35
    return None

def loss(tag):
    return list(csv.DictReader(open(ROOT/(tag+'.loss.csv'))))

if __name__=='__main__':
    import os


    a=loss('base')
    records=[]
    for path in sorted(ROOT.glob('*.run.csv')):
        tag=path.name.split('.')[0]
        if tag=='base':continue
        mask=masks(tag)
        if mask is None:continue
        b=loss(tag)
        changed=set()
        before=after=flipped=flipped_before=edits=0
        drift=0.0
        for u,v in zip(a,b):
            assert (u['pos'],u['doc'],u['id'])==(v['pos'],v['doc'],v['id'])
            d=int(u['doc'])
            # y_j has not yet been consumed when the model predicts y_j.
            if d in changed:
                after+=1
                flipped+=int(u['top']!=v['top'])
            else:
                before+=1
                drift=max(drift,abs(float(u['nll'])-float(v['nll'])))
                flipped_before+=int(u['top']!=v['top'])
            if not mask[int(u['id'])]:
                changed.add(d)
                edits+=1
        records.append(dict(tag=tag,docs_with_nonexact_targets=len(changed),
                            nonexact_targets=edits,positions=len(b),unexposed=before,
                            exposed=after,top_changes_before=flipped_before,
                            top_changes_after=flipped,max_abs_nll_drift_before=drift))
        assert len(a)==len(b) and before+after==len(a)
        print(tag,edits,after,flipped,flipped_before,drift)
    if records:
        with open(ROOT/'exposure.csv','w') as f:
            w=csv.DictWriter(f,lineterminator='\n',fieldnames=records[0])
            w.writeheader()
            w.writerows(records)
