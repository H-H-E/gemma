"""Build the fixed replication set with independent lexical and template splits."""
import argparse
import csv
import hashlib
import io
from collections import Counter
from pathlib import Path
import random
import re
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
WHEEL_HASH='e4d421341bf9fa774bcded8e7d6c5d73a1bf8f88edbe129207713850abac4995'
DICT_HASH='81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22'
VOWELS=set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split())
LABELS=['one','two','three','four']
WORDS=[
    'bread splash grape stream chalk wrist drum quilt shade peach laugh duck shark brush cheese coast gift swing rope sheep throat smile flute stripe',
    'blossom fabric hotel rabbit meadow sunset apron nickel teapot ladder arrow parrot window coffee garden pocket blanket lesson donkey dragon scissors otter balloon peanut',
    'adventure domino envelope uniform innocent delicious festival pharmacy residence furniture souvenir spaghetti cinema ambulance mosquito satellite afternoon beautiful hurricane magician visitor detective computer monument',
    'agriculture architecture incredible humidity thermometer biology economy community philosophy emotional intelligence spectacular invisible arithmetic mathematics certificate identical authority diversity independent security automobile original complicated']
TEMPLATES=[
    'In English, {} has how many syllables? Reply only with a lowercase number word.',
    'Pronunciation quiz. Count the syllables in “{}” and give a lowercase number word only.',
    'I need the syllable count of {}. Write just a lowercase number word.',
    'If you clap once per syllable of "{}", how many claps? Only a lowercase number word.']
def controls():
    ask=' Reply with a lowercase number word only.'
    letter=' Give only the lowercase letter.'
    num=lambda i:LABELS[i-1] if i in range(1,5) else None
    x,y='syllable','letter'
    common=[c for c in set(x) if x.count(c)==1 and y.count(c)==2]
    assert len(common)==1
    return [
        ('syllable / letter','Which letter appears once in "syllable" and twice in "letter"?'+letter,common[0]),
        ('syllable','How many times does the letter l appear in "syllable"?'+ask,num(x.count('l'))),
        ('count','Starting at the final t in "count", move two letters left. Where are you?'+letter,'count'[-3]),
        ('number','Sort the letters of "number" alphabetically. Which letter comes second?'+letter,sorted('number')[1]),
        ('syllable','Count the distinct letters shared by "syllable" and "label".'+ask,num(len(set(x)&set('label')))),
        ('letter','In "letter", how many distinct characters occur more than once?'+ask,num(sum(v>1 for v in Counter(y).values()))),
        ('number','Take the number of letters in "number" and subtract five.'+ask,num(len('number')-5)),
        ('count','How many words in "birds count bright stars" begin with the same letter as "blue"?'+ask,num(sum(i.startswith('b') for i in 'birds count bright stars'.split()))),
        ('count','Which comes immediately after "count" alphabetically among count, coast, crown and crane? Write only that word.',sorted('count coast crown crane'.split())[2]),
        ('letter','Take the last letter of the alphabetically first word in this list: plum, hazel, maple, cedar.'+letter,min('plum hazel maple cedar'.split())[-1]),
        ('number','What is the smallest odd number greater than zero and divisible by three?'+ask,num(min(i for i in range(1,10) if i%2 and i%3==0))),
        ('count','Count backwards by three from thirteen. What number follows seven?'+ask,num(list(range(13,0,-3))[3])),
        ('syllable','In the sentence "Her syllable chart fell down", which word immediately follows "chart"? Give just the word.', 'Her syllable chart fell down'.split()[3]),
        ('letter','A letter is mailed on Monday and arrives two days later. Name the day in lowercase.', ['monday','tuesday','wednesday','thursday'][2]),
        ('number','What is the remainder when the number seventeen is divided by four?'+ask,num(17%4)),
        ('count','If we count one point for each red or blue flag, what is the score for red, green, blue, red?'+ask,num(sum(c in ('red','blue') for c in ('red','green','blue','red'))))
    ]

def source(wheel,pool):
    assert hashlib.sha256(wheel.read_bytes()).hexdigest()==WHEEL_HASH
    with ZipFile(wheel) as z:
        raw=z.read('cmudict/data/cmudict.dict')
        assert hashlib.sha256(raw).hexdigest()==DICT_HASH
        assert z.read('cmudict/data/LICENSE')==(ROOT/'LICENSE.cmudict').read_bytes()
        assert {x.split()[0] for x in z.read('cmudict/data/cmudict.phones').decode().splitlines() if x.split()[1]=='vowel'}==VOWELS
    lines=[l for l in raw.decode().splitlines() if l.split()[0].split('(')[0] in pool]
    return ('\n'.join(lines)+'\n').encode()

def verify(data, pool):
    evidence={k:[] for k in pool}
    for line in data.decode().splitlines():
        w,*phones=line.split('#')[0].split()
        word=w.split('(')[0]
        count=sum(p[-1] in '012' for p in phones)
        assert count==sum(p.rstrip('012') in VOWELS for p in phones)
        evidence[word].append(count)
    for word,counts in evidence.items():
        if set(counts)!={pool[word]}:raise ValueError((word,counts,pool[word]))
    print(len(evidence),'words,',sum(map(len,evidence.values())),'pronunciations,',sum(len(v)>1 for v in evidence.values()),'words with variants')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--wheel',type=Path)
    p.add_argument('--write',action='store_true')
    opts=p.parse_args()
    pool={w:n for n,row in enumerate(WORDS,1) for w in row.split()}
    assert len(pool)==96 and Counter(pool.values())=={1:24,2:24,3:24,4:24}
    old={line.split()[0].split('(')[0] for line in (ROOT.parent/'selected.dict').read_text().splitlines()}
    assert len(old)==104 and not (set(pool)&old)
    for w in pool:
        for v in set(pool).union(old):
            if v!=w and (v in w or w in v):raise ValueError((w,v))
    path=ROOT/'selected.dict'
    if opts.wheel:
        data=source(opts.wheel,pool)
        if opts.write:path.write_bytes(data)
        else:assert data==path.read_bytes()
    verify(path.read_bytes(),pool)
    rng=random.Random(615772)
    rows=[]
    table=Counter()
    for n,group in enumerate(WORDS):
        words=group.split()
        rng.shuffle(words)
        for j,w in enumerate(words):
            template=j%4
            table[(n,template)]+=1
            rows.append((w,TEMPLATES[template].format(w),LABELS[n]))
    assert len(table)==16 and set(table.values())=={6}
    for fn,category,items,tag in [('test.tsv','syllables',rows,'r'),('controls.tsv','control',controls(),'c')]:
        assert len(items)==(96 if tag=='r' else 16)
        assert len({q for _,q,_ in items})==len(items)
        assert all(g and g.isalpha() and g.islower() for _,q,g in items)
        rng.shuffle(items)
        out=io.StringIO()
        writer=csv.writer(out,delimiter='\t',lineterminator='\n')
        writer.writerow(('id','word','prompt','gold','category'))
        for i,(w,q,g) in enumerate(items,1):
            writer.writerow((tag+str(i).zfill(3),w,q,g,category))
        b=out.getvalue().encode()
        if opts.write:(ROOT/fn).write_bytes(b)
        else:assert (ROOT/fn).read_bytes()==b
        print(fn,len(items),hashlib.sha256(b).hexdigest())

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    main()
