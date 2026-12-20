from common import *
rows=[]
for t in ['orig','lean','script','bridge']:
    d='results/speed/'+t
    a=read(d+'.chat.csv')
    e=read(d+'.time.csv')[0]
    assert len(a)==5 and all(q['generated']=='16' and q['stopped']=='0' for q in a)
    assert len(set(r['reply_hex'] for r in a))==1
    a=a[1:] # one warmup
    speed=[15000/float(r['decode_ms']) for r in a]
    rows.append(dict(tag=t,threads=6,prompt_tokens=a[0]['prompt_tokens'],new_tokens=16,repeats=len(a),
      load_ms=e['load_ms'],peak_kib=e['peak_kib'],ttft_median_ms=round(float(np.median([float(r['first_ms']) for r in a])),3),
      tokens_s=round(float(np.median(speed)),3),min_tokens_s=round(min(speed),3),max_tokens_s=round(max(speed),3)))
save(rows,'results/speed/summary.csv')
print(Path('results/speed/summary.csv').read_text())
