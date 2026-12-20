"""Exploratory paired decomposition by original answer correctness."""
from common import *
from math import comb
def outcomes(a):
    return np.concatenate([np.array([r['pred']==k['gold'] for r,k in zip(read('results/'+d+a+'.mcq.csv'),read('results/'+p+'labels.csv'))]) for d,p in [('raw/',''),('second/','second/')]])
def compare():
    ref=outcomes('ref')
    assert int(ref.sum())==202 and len(ref)==320
    rows=[]
    for a in ['spread','micro','bridge']:
        x=outcomes(a)
        for b in ['optic','tiered','bridge']:
            if a==b:continue
            y=outcomes(b)
            for mask,label in ((ref,'original_correct'),(~ref,'original_wrong')):
                w,l=int((mask&x&~y).sum()),int((mask&~x&y).sum())
                prob=min(1.,2.*sum(comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l))
                rows.append(dict(candidate=a,comparator=b,subset=label,n=mask.sum(),candidate_correct=(mask&x).sum(),
                                 comparator_correct=(mask&y).sum(),wins=w,losses=l,p_unadjusted=round(prob,7)))
    save(rows,'results/preservation.csv')
if __name__=='__main__':compare()
