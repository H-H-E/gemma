"""Rebuild and verify the frozen syllable task from a small CMUdict extract."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from random import Random
import re
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
WHEEL='e4d421341bf9fa774bcded8e7d6c5d73a1bf8f88edbe129207713850abac4995'
SOURCE='81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22'
LABELS=('one','two','three','four')
VOWELS=set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split())
WORDS={
'train':[
'bridge night blue judge mint stone lamp cliff breeze thumb chair gold sharp grain desk spoon',
'pencil apple monkey music jacket cactus robin tiger gentle rocket ribbon lemon planet basket winter secret',
'elephant octopus umbrella cinnamon telephone animal tomato hospital calendar bicycle pelican energy coconut holiday alphabet butterfly',
'alligator helicopter macaroni decoration elevator education asparagus avocado celebration calculator information harmonica competition automatic invitation population'],
'val':[
'knee moth paint book',
'napkin button comet zebra',
'gorilla melody kangaroo buffalo',
'operation caterpillar transportation conversation'],
'test':[
'guide leaf mouse school bench clock',
'giraffe muffin purple kitchen signal turtle',
'lavender volcano tornado orchestra dinosaur cucumber',
'combination explanation democracy destination technology reputation']}
PROMPTS={
    'train':[
        'How many syllables are in {}? Reply with one lowercase number word.',
        'Count the syllables in "{}". Give just the number in lowercase English words.',
        'How many syllables does the word {} have? Answer with one lowercase number word.',
        'Say {} aloud. How many syllables? Respond only with the lowercase number word.'],
    'val':[
        'In spoken English, how many syllables are in {}? Give the lowercase number word only.',
        'For the word "{}", count its syllables. Return only the lowercase number word.'],
    'test':[
        'How many syllables do you hear in {}? Write only the number as a lowercase word.',
        'Give the syllable count for "{}" in English. Respond with a single lowercase number word.',
        'When you pronounce {}, how many syllables are there? Use only a lowercase number word.']
}

def from_wheel(path,pool):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==WHEEL
    with ZipFile(path) as archive:
        raw=archive.read('cmudict/data/cmudict.dict')
        assert hashlib.sha256(raw).hexdigest()==SOURCE
        assert archive.read('cmudict/data/LICENSE')==(ROOT/'LICENSE.cmudict').read_bytes()
        types=archive.read('cmudict/data/cmudict.phones').decode().splitlines()
        assert {l.split()[0] for l in types if l.split()[1]=='vowel'}==VOWELS
    selected=[]
    for line in raw.decode().splitlines():
        if line.split()[0].split('(')[0] in pool:selected.append(line)
    return ('\n'.join(selected)+'\n').encode()

def check_dict(data,pool):
    counts={w:set() for w in pool}
    for line in data.decode().splitlines():
        key,*phones=line.split('#')[0].split()
        word=re.sub(r'\(\d+\)$','',key)
        n=sum(p[-1] in '012' for p in phones)
        assert n==sum(p.rstrip('012') in VOWELS for p in phones)
        counts[word].add(n)
    assert all(len(n)==1 for n in counts.values())
    return {w:next(iter(v)) for w,v in counts.items()}

def controls():
    # Within each of three unrelated tasks every target occurs exactly once.
    out=[]
    for n,(w,values) in enumerate(zip(('a','go','red','kite'),((8,7),(9,7),(7,4),(9,5))),1):
        a,b=values
        out.append((w,f'How many letters are in "{w}"? Reply with one lowercase number word.',len(w)))
        out.append((str(a)+'-'+str(b),f'What is {a} minus {b}? Give only one lowercase number word.',a-b))
        seq=' '.join(['fox','grape','map','ink'][:n])
        out.append((seq,f'Count the words in "{seq}". Reply with a single lowercase number word.',len(seq.split())))
    return out

def render():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheel',type=Path)
    parser.add_argument('--write',action='store_true')
    opts=parser.parse_args()
    rng=Random(241259)
    pool=[w for groups in WORDS.values() for g in groups for w in g.split()]
    assert len(set(pool))==len(pool)==104 and all(w.isalpha() and w.islower() for w in pool)
    assert not any(x in y for x in pool for y in pool if x!=y)
    extract=ROOT/'selected.dict'
    if opts.wheel:
        data=from_wheel(opts.wheel,pool)
        if opts.write:extract.write_bytes(data)
        else:assert data==extract.read_bytes()
    counts=check_dict(extract.read_bytes(),pool)
    documents={}
    for split,groups in WORDS.items():
        rows=[]
        for n,g in enumerate(groups,1):
            templates=PROMPTS[split]
            for j,word in enumerate(g.split()):
                assert counts[word]==n
                rows.append((word,templates[j%len(templates)].format(word),counts[word]))
        documents[split]=rows
    documents['test-controls']=controls()
    for split,rows in documents.items():
        rng.shuffle(rows)
        n={'train':16,'val':4,'test':6,'test-controls':3}[split]
        assert [sum(v==k for _,_,v in rows) for k in range(1,5)]==[n]*4
        out=io.StringIO()
        writer=csv.writer(out,delimiter='\t',lineterminator='\n')
        writer.writerow(('id','word','prompt','gold','category'))
        category='control' if split=='test-controls' else 'syllables'
        for i,(w,prompt,k) in enumerate(rows,1):
            writer.writerow((f'{split}-{i:03}',w,prompt,LABELS[k-1],category))
        file=ROOT/(split+'.tsv')
        payload=out.getvalue().encode()
        if opts.write:file.write_bytes(payload)
        else:assert file.read_bytes()==payload
        print(split,len(rows),hashlib.sha256(payload).hexdigest())

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    render()
