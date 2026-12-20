from common import *
import html
rows=read('results/pooled/summary.csv')[1:]
storage={r['tag']:r for r in read('results/storage.csv')}
names=['Old allocation','Frequency','Isolated impact','Adaptive','Spelling-aware','Lean','Lean + rank 16']
ink='#192f42';muted='#506779';accent='#087765';border='#dae3e8'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="570" viewBox="0 0 1080 570" role="img"><title>Matched savings and text loss on 176 unseen texts</title><rect width="1080" height="570" fill="#fbfcfb"/>']
def rect(x,y,w,h,color):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
def text(x,y,s,n=18,color=ink,weight=400,align='start'):
    svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans,Arial,sans-serif" font-weight="{weight}" font-size="{n}" fill="{color}" text-anchor="{align}">{html.escape(s)}</text>')
def line(x1,y1,x2,y2,c,w=1):
    svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{c}" stroke-width="{w}"/>')
text(34,40,'Gemma 4 E2B IT   /   Fixed-width restoration',25,ink,700)
text(34,71,'Same-format storage savings and changes in bits per byte on 176 texts',18,muted)
for x,s in [(34,'Model'),(267,'Saved'),(384,'Lost¹'),(479,'Text loss with 95% interval'),(932,'Change')]:
    text(x,121,s,17,muted,700)
rect(24,334,1030,45,'#e0f2eb')
for x in (0,.5,1,1.5,2,2.5):
    xx=480+166*x
    line(xx,138,xx,477,border if x!=1 else '#cc7042',1 if x!=1 else 2)
    text(xx,498,f'{x:g}%',15,muted,400,'middle')
for i,(r,name) in enumerate(zip(rows,names)):
    y=164+48*i
    c=accent if i==4 else ink
    text(34,y+6,name,18,c,700 if i==4 else 400)
    text(267,y+6,"%.2f%%"%float(storage[r['tag']]['saved_same_codec_pct']),18,c)
    text(404,y+6,r['lost'],18,c,600,'middle')
    low,mid,hi=[480+166*float(r[k]) for k in ('ci_low','delta_pct','ci_high')]
    line(low,y,hi,y,c,2)
    for xx in (low,hi):line(xx,y-5,xx,y+5,c,2)
    svg.append(f'<circle cx="{mid}" cy="{y}" r="6" fill="{c}"/>')
    text(932,y+6,'+%.2f%%'%float(r['delta_pct']),18,c,700)
text(34,533,'¹ Previously correct answers lost out of 46. Orange line marks the 1% pooled loss tolerance.',16,muted)
text(34,555,'Intervals use paired document resampling. Template dependence limits their interpretation.',15,muted)
svg.append('</svg>')
Path('../../docs/recovery.svg').write_text('\n'.join(svg)+'\n')
