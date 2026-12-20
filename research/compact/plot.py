"""Render the publication charts from metric logs with no plotting dependencies."""
import csv,json
from pathlib import Path
from html import escape
base=3041378400
def records(path):
    with open(path) as f:return list(csv.DictReader(f))
def size(tag):
    return json.loads(Path(f'results/transport/{tag}.json').read_text())['e2c']
def start(h,title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{h}" viewBox="0 0 1100 {h}" role="img"><title>{title}</title>',
            f'<rect width="1100" height="{h}" rx="15" fill="#f7f9f8"/>',
            '<g font-family="Arial,Helvetica,sans-serif" fill="#15383b">']
def label(x,y,s,n=18,fill='#15383b',weight=400,anchor='start'):
    body.append(f'<text x="{x}" y="{y}" font-size="{n}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')
def line(x1,y1,x2,y2,color='#d3dfdd',w=1):
    body.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" fill="none" stroke-width="{w}"/>')
def write(path):
    Path(path).write_text('\n'.join(body+['</g></svg>'])+'\n')
body=start(409,'Physical files for different workloads')
label(38,46,'How much fits in the file?',28,weight=700)
label(38,79,'Gemma 4 E2B IT  /  Linux CPU  /  decimal GB  /  deployed files including the bank guard',18,'#506b6c')
rows=[('Original GGUF',base,'#244c56'),('65,536 exact rows',size('pm_64_0'),'#246e79'),
      ('31,389 exact rows',size('pu_12_0'),'#008470'),('Known inputs only',size('reserved')+32768,'#985329')]
for i,(n,b,c) in enumerate(rows):
    y=125+i*58
    label(38,y+6,n,19,weight=600)
    body.append(f'<rect x="258" y="{y-15}" width="557" height="30" fill="#e3ecea" rx="4"/>')
    body.append(f'<rect x="258" y="{y-15}" width="{557*b/base:.3f}" height="30" fill="{c}" rx="4"/>')
    label(846,y+7,f'{b/1e9:.3f} GB',20,weight=700)
    label(1058,y+7,'baseline' if i==0 else f'−{100*(1-b/base):.1f}%',18,c,600,'end')
line(38,342,1060,342)
label(38,376,'The two general models lost answers on fresh prompts. The last build can decline unsupported requests.',18,'#526666')
write('../../docs/english-size.svg')

body=start(525,'Initial English screening at fixed bit width')
label(38,45,'Pruning the extra input table was less damaging',26,weight=700)
label(38,78,'Change in bits per byte relative to the original, 88 screening passages. Lower is better.',18,'#506b6c')
xs=lambda x:100+905*(x-1.5)/.4
ys=lambda y:427-20.8*y
data={r['tag']:r for r in records('results/summary.csv')}
for j in range(9):
    x=xs(1.5+j*.05)
    line(x,140,x,427)
    label(x,455,f'{1.5+j*.05:.2f}',15,'#526666',anchor='middle')
for j in range(0,14,2):
    y=ys(j)
    line(100,y,1005,y)
    label(80,y+6,str(j)+'%',16,'#526666',anchor='end')
line(100,ys(1),1005,ys(1),'#728c87',1.4)
label(552,495,'GGUF size before lossless packing (GB)',18,anchor='middle')
for ids,c,x,title in [
    (['family64','family80','family96'],'#ae482c',55,'Vocabulary cut'),
    (['hot16','hot32','hot64'],'#725492',298,'Zero fallback'),
    (['p_16_0','p_32_0'],'#167c89',525,'PCA fallback'),
    (['pu_8_0','pu_12_0'],'#006447',760,'PCA + Unicode')]:
    line(x,112,x+33,112,c,4)
    label(x+45,118,title,17,c,600)
    pts=[(xs(int(data[t]['bytes'])/1e9),ys(float(data[t]['delta'])*100)) for t in ids]
    for i,(a,b) in enumerate(pts):
        if i:line(*pts[i-1],a,b,c,3)
        body.append(f'<circle cx="{a}" cy="{b}" r="6" fill="{c}" stroke="white" stroke-width="1.5"/>')
label(1000,ys(1)-9,'1% pooled limit',15,'#466866',anchor='end')
write('../../docs/english-screen.svg')
