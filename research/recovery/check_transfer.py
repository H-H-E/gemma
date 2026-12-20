"""Use the independent reader to verify specialist transfer and item-level fidelity."""
from pathlib import Path
import sys,struct
import check_special as c
R=c.ROOT/'results'
C=R/'combined'
def main():
    q=c.load_group('rep')
    prompts=c.read(c.ROOT/'blind3/prompts.tsv')
    gold={r['id']:r['gold'] for r in c.read(c.ROOT/'blind3/gold.tsv')}
    both=q+[dict(r,gold=gold[r['id']]) for r in prompts]
    for f,expected in c.meta(C/'frozen.json').items():
        blob=''.join(r['prompt']+'\n' for r in both).encode() if f=='ordered_prompts_sha256' else (c.ROOT/f).read_bytes()
        c.require(c.digest(blob)==expected,'Combined lock '+f)
    factors=c.load_adapter('guarded','--hidden' in sys.argv)
    a,b=[c.logged(C/f'{key}.csv',both) for key in ('bridge','bridge_guarded')]
    compare=c.read(R/'blind3/bridge.chat.csv')
    c.require([r['reply_hex'] for r in a[112:]]==[r['reply_hex'] for r in compare],'Thread count sensitivity')
    src=c.logged(c.RESULTS/'rep_orig.csv',q)
    third=c.read(R/'blind3/orig.chat.csv')
    baseline=[z['right'] for z in src]+[bool(int(x['stopped'])) and bytes.fromhex(x['reply_hex']).decode('utf8','replace').strip()==y['gold'] for x,y in zip(third,both[112:])]
    c.require(len(a)==len(b)==len(baseline)==144,'Missing data')
    if '--hidden' in sys.argv:
        blocks=[(c.WORK/f'comb_{tag}.hidden').read_bytes() for tag in ('bridge','bridge_guarded')]
        c.require(blocks[0]==blocks[1] and len(blocks[0])==144*1536*4,'Paired states')
        err=0.
        for i,(h,) in enumerate(struct.iter_unpack('<6144s',blocks[0])):
            x=struct.unpack('<1536f',h)
            pred=c.update(a[i]['scores'],c.residuals(x,factors))
            err=max(err,max(abs(v-w) for v,w in zip(pred,b[i]['scores'])))
        c.require(err<1e-5,'Logit error')
        print('Max reconstructed logit error',err)
    stats=c.read(C/'summary.csv')
    c.require(len(stats)==3,'Missing transfer rows')
    for k,(lo,hi) in enumerate([(0,96),(96,112),(112,144)]):
        x={i for i in range(lo,hi) if a[i]['right']}
        y={i for i in range(lo,hi) if b[i]['right']}
        o={i for i in range(lo,hi) if baseline[i]}
        changed=sum(a[i]['answer']!=b[i]['answer'] for i in range(lo,hi))
        expect=[hi-lo,len(o),len(x),len(y),changed,len(x-y),len(y-x),len(o-x),len((o-x)&y),len(o-y)]
        c.require(expect==[int(v) for v in list(stats[k].values())[1:]],'Paired outcomes')
    print('Combined model verified on 144 prompts')
    for tag in ['orig','lean','syllables','guarded']:
        scores=c.logged(c.RESULTS/f'rep_{tag}.csv',q)
        print(tag,'lost among the original 78 correct',sum(base and not row['right'] for base,row in zip(baseline[:96],scores)))
if __name__=='__main__':main()
