from common import *
from data import pud,tok
import sys
def select(rows,n,seed):
    rng=np.random.default_rng(seed)
    g=[r for c in sorted({i['category'] for i in rows}) for r in rng.permutation([i for i in rows if i['category']==c])[:n]]
    return list(rng.permutation(g))
def write(tag,rows,questions):
    lines=[('T\t'+r['text'] if 'text' in r else 'S\t'+r['prompt']+'\t'+r['gold']) for r in rows]+['Q\t'+r['prompt'] for r in questions]
    assert all('\n' not in l and '\r' not in l for l in lines)
    Path('work/'+tag+'.in').write_text('\n'.join(lines)+'\n')
    Path('work/'+tag+'.json').write_text(json.dumps(dict(texts=rows,questions=questions),ensure_ascii=False))
    print(tag,len(rows),len(questions),sum(len(l) for l in lines),flush=True)
if __name__=='__main__':
    train=read('synthetic/train.tsv')
    chats=read('synthetic/train_chat.tsv')
    dev=select(read('synthetic/dev.tsv'),10,555)
    dq=read(CP/'confirm/chat.tsv')
    if 'blind' in sys.argv:
        seen=set()
        for subset,field in ((train,'text'),(chats,'prompt'),(dev,'text'),(dq,'prompt')):
            seen.update(r[field].strip().casefold() for r in subset)
        for k,tag in enumerate(('blind1','blind2')):
            texts=read(tag+'/texts.tsv')
            texts.extend(dict(category='pud',id=f'pud-{i}',text=s) for i,s in enumerate(pud('test')) if i%25==k)
            qs=read(tag+'/prompts.tsv')
            assert len(texts)==88 and len(qs)==32
            for z in texts+qs:
                s=z.get('prompt',z.get('text')).strip().casefold()
                assert s and s not in seen
                seen.add(s)
            write(tag,texts,qs)
        print('No literal collisions')
    else:
        write('train',select(train,18,918)+select(chats,18,927),[])
        write('dev',dev,dq)
        Path('results/dev').mkdir(exist_ok=True)
        Path('results/dev/selected.json').write_text(json.dumps([r['id'] for r in dev],indent=2)+'\n')
        seq,ok=tok(SRC,[r['text'] for r in train]+[r['prompt']+' '+r['gold'] for r in chats],'synth')
        assert ok.all()
        cc=np.bincount(np.concatenate(seq),minlength=N)
        print('Synthetic positions',cc.sum(),'unique',(cc>0).sum(),'old misses',(cc[~oldmask()]>0).sum())
        np.save('work/synth.npy',cc)
