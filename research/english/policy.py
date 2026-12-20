"""Reconstruct the frozen English policy masks from the E2B Stack archive."""
from pathlib import Path
import csv,sys,os
import numpy as np
import regex

ROOT=Path(os.environ['GEMMA_STACK']).expanduser().resolve()
HERE=Path(__file__).resolve().parent
BASE=2582009317
N=262144

def vocab():
    save=Path.cwd()
    os.chdir(ROOT)
    try:
        sys.path.insert(0,str(ROOT))
        from select_rows import vocab as lookup
        return lookup()
    finally:
        os.chdir(save)

def policies():
    ty,strings=vocab()
    en=np.load(ROOT/'eng.npz')['peak']
    names=np.load(ROOT/'namesignal.npz')['count']
    k=np.load(ROOT/'plans/safe.npz')['k'].astype('i8')
    train=np.bincount(np.fromfile(ROOT/'cal_ids.bin','<i4'),minlength=N)
    assert (en>0).sum()==108841 and (names>0).sum()==1114 and ((35-k)*176).sum()==1300862816
    def keep(fn):
        return np.array([bool(fn(x)) for x in strings])
    foreign=regex.compile(r'(?V1)[[\p{Letter}]--[\p{Script=Latin}]]')
    single=keep(lambda x:len(x.strip())<=1)
    symbols=keep(lambda x:not any(c.isalpha() for c in x))
    ascii_pieces=keep(lambda x:x.isascii())
    nonlat=keep(foreign.search)
    digits=keep(lambda x:any(c.isdigit() for c in x))
    fixed=(ty!=1)|digits|symbols|(names>0)|(train>0)
    lex=fixed|(en>0)
    mask={'latin':lex|~nonlat|single,'ascii':lex|ascii_pieces|single,'lexical':lex|single,
          'lean':lex|keep(lambda s:len(s)==1 and ord(s[0])<128),
          'ascii_base':fixed|ascii_pieces}
    for budget in [131072,98304,65536]:
        x=fixed|single
        assert x.sum()<budget
        idx=np.where(~x)[0]
        select=idx[np.argsort(-en[idx],kind='stable')[:budget-int(x.sum())]]
        x[select]=True
        mask['top'+str(budget)]=x
    return k,mask

def savings(k,mask):
    cost=(35-k)*176
    rows=[]
    for tag,m in mask.items():
        ple=int(cost[~m].sum())
        tied=int(214412347-m.sum()*864)
        overhead=64+N+N//8
        save=ple+tied-overhead
        rows.append(dict(tag=tag,kept=int(m.sum()),removed=int((~m).sum()),ple_saved=ple,
                         tied_net=tied,index_bytes=overhead,saved=save,size=BASE-save,
                         extra=100*save/BASE,total=100*(1-(BASE-save)/3041378400)))
        print(tag,m.sum(),BASE-save)
    with (HERE.parents[1]/'results/english.csv').open() as f:
        ref={r['policy']:r for r in csv.DictReader(f)}
    for r in rows:
        m=ref[r['tag']]
        assert int(m['token_ids_retained'])==r['kept']
        assert abs(float(m['extra_mb_rounded'])*1e6-r['saved'])<=5100
    with (HERE/'policies.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(HERE/'masks.npz',k=k.astype('u1'),**mask)

if __name__=='__main__':
    if not __debug__:
        sys.exit('Enable assertions.')
    savings(*policies())
