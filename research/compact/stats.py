"""Stratified paired bootstrap for the observed loss ratio, not a selection correction."""
from pathlib import Path
import csv,os
import numpy as np
from inputs import ROOT
from score import save,load

def main():
    rows=load('paired.csv')
    seeds=69317
    trials=10000
    summaries=[]
    groups=sorted({r['category'] for r in rows})
    for tag in sorted({r['tag'] for r in rows}):
        if tag=='base':continue
        rng=np.random.default_rng(seeds)
        total=np.zeros((trials,2))
        for g in groups+['all']:
            if g=='all':
                sums=total
            else:
                a=[(float(r['bits']),float(r['bits'])-float(r['delta_bits'])) for r in rows
                   if r['tag']==tag and r['category']==g]
                assert len(a)==(40 if g=='pud' else 12)
                samples=rng.integers(len(a),size=(trials,len(a)))
                sums=np.asarray(a)[samples].sum(1)
                total+=sums
            delta=sums[:,0]/sums[:,1]-1
            lo,hi=np.percentile(delta,[2.5,97.5])
            summaries.append(dict(tag=tag,group=g,trials=trials,seed=seeds,
                                  low=round(float(lo),7),high=round(float(hi),7)))
    save('intervals.csv',summaries)

if __name__=='__main__':main()
