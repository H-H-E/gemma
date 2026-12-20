"""Summarize one unscored warm-up and three fixed-sequence measurements."""
from common import *
import statistics as s
r=read('results/speed.csv')
assert len(r)==36
groups=list(dict.fromkeys(v['tag'] for v in r))
assert len(groups)==9
out=[]
for tag in groups:
    rows=[x for x in r if x['tag']==tag]
    assert len(rows)==4 and [int(x['doc']) for x in rows]==list(range(4))
    n=[int(x['inputs']) for x in rows]
    if tag=='ref':ref=n
    assert n==ref and all(r['steps']=='12' for r in rows)
    m=lambda key:float(s.median(float(x[key]) for x in rows[1:]))
    assert all(abs(float(x['tps'])*float(x['decode_ms'])-12000)<.15 for x in rows)
    out.append(dict(tag=tag,load_s=round(m('load_ms')/1000,4),median_prefill_ms=round(m('first_ms'),4),
                    median_tok_s=round(m('tps'),4),median_ms_token=round(m('decode_ms')/12,4),
                    process_peak_mib=round(max(int(x['peak_kib']) for x in rows)/1024,2)))
save(out,'results/hardware.csv')
for r in out:print(r)
