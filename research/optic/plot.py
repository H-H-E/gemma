"""Render the two panels and pooled uncertainty from the recorded observations."""
import csv
from pathlib import Path
from html import escape
def read(p):
    with open('results/'+p+'.csv') as f:return list(csv.DictReader(f))
s={r['tag']:r for r in read('summary')}
p={r['tag']:r for r in read('replication') if r['panel']=='pooled'}
q={r['tag']:r for r in read('replication') if r['panel']=='replication'}
dark='#142a3e';felt='#066860';muted='#476174'
a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 622" width="1180" height="622" role="img" aria-labelledby="title desc">',
   '<title id="title">Gemma 4 E2B IT, independent panels of 160 questions</title>',
   '<desc id="desc">The chart compares two same-model controls, the previous PCA model and two OPTIC hybrids. Intervals are paired bootstrap estimates of capped retention.</desc>',
   '<rect width="1180" height="622" fill="#fafbf9"/>',
   '<g font-family="DejaVu Sans,Arial,sans-serif" font-variant-numeric="tabular-nums">']
def txt(x,y,text,size=15,fill=dark,weight=400,align='start'):
    a.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{align}">{escape(str(text))}</text>')
def line(x,y,x2,y2,color='#dfe6e6',w=1):
    a.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{w}" stroke-linecap="round"/>')
txt(34,40,'GEMMA 4 E2B IT     /     FIXED WEIGHT PRECISION     /     TWO DISJOINT PANELS',14,felt,700)
txt(34,83,'Storage and benchmark retention',32,dark,700)
txt(34,113,'The same four tasks appear in each panel. Correct answers and capped retention measure different things.',17,muted)
labels=[(34,'Model','start'),(295,'File','end'),(388,'Saved','end'),(499,'First','end'),(599,'Second','end'),(706,'Pooled','end'),(754,'Capped retention','start')]
for x,t,h in labels:txt(x,164,t,15,dark,700,h)
for x,t in [(295,'GB'),(388,'vs E2C'),(499,'/160'),(599,'/160'),(706,'/320')]:txt(x,186,t,13,muted,400,'end')
minimum=min(85,int(min(float(v['low']) for v in p.values())//5)*5)
px=lambda pct:759+301*(pct-minimum)/(100-minimum)
for f in range(minimum,101,5):
    x=px(f)
    line(x,204,x,501,'#b5dad2' if f==90 else '#d9e2e4')
    txt(x,186,f'{f}%',13,felt if f==90 else muted,600,'middle')
line(34,199,1146,199,'#a0b7ba')
pairs=[('ref','Original'),('bridge','Previous PCA'),('optic','OPTIC · single'),('tiered','OPTIC · tiered'),('spread','Hybrid · primary'),('micro','Hybrid · micro')]
for i,(tag,label) in enumerate(pairs):
    y=229+i*50
    v=p[tag];u=s[tag];c=felt if tag in ('spread','micro') else dark
    if tag=='spread':a.append(f'<rect x="24" y="{y-25}" width="1133" height="49" rx="7" fill="#e2f4ec" fill-opacity="0.7"/>')
    txt(34,y+6,label,17,c,700 if tag=='spread' else 500)
    for x,val in [(295,f"{int(u['bytes'])/1e9:.3f}"),(388,f"{float(u['saving_pct']):.2f}%"),(499,u['correct']),(599,q[tag]['correct']),(706,v['correct'])]:
        txt(x,y+6,val,16,c,600 if x==706 else 400,'end')
    if tag!='ref':
        l,h=map(lambda k:px(float(v[k])),['low','high'])
        line(l,y,h,y,c,2)
        for j in (l,h):line(j,y-5,j,y+5,c,2)
    t=float(v['retention'])
    a.append(f'<circle cx="{px(t)}" cy="{y}" r="6.5" fill="{c}" stroke="#fafbf9" stroke-width="1.5"/>')
    txt(1146,y+6,f'{t:.1f}%',16,c,700,'end')
    line(34,y+25,1146,y+25)
txt(34,545,'Dots show pooled retention. Whiskers show 95% paired bootstrap intervals from 20,000 resamples.',16,muted)
txt(34,575,'Each task is capped at 100% before taking the geometric mean. Both OPTIC controls are local CPU fits.',16,muted)
a.append('</g></svg>')
Path('../../docs/optic.svg').write_text('\n'.join(a)+'\n')
