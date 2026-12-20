"""Offline answer and data checks. Set --tokenizer EXE MODEL for vocabulary-only counts."""
import argparse
import csv
import re
import struct
import subprocess
import unicodedata as ud
from collections import Counter
from pathlib import Path
from statistics import mean

base = Path(__file__).resolve().parent
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('--tokenizer', nargs=2)
opts = cli.parse_args()

def read(name, fields, n):
    with (base / (name+'.tsv')).open(encoding='utf8') as f:
        rows = list(csv.reader(f, delimiter='\t'))
    assert rows[0] == fields.split() and len(rows) == n+1
    assert all(len(r) == len(rows[0]) and all(x.strip() == x and x for x in r) for r in rows)
    return rows[1:]

c, ids, q = zip(*read('prompts','category id prompt', 32))
gold_ids, gold = zip(*read('gold','id gold', 32))
tc, ti, texts = zip(*read('texts','category id text',24))
assert ids == gold_ids == tuple(f's{i:02}' for i in range(1,33))
assert ti == tuple(f't{i:02}' for i in range(1,25))
assert Counter(c) == dict(names=12, general=8, code=6, math=6)
assert Counter(tc) == dict(language=8, code=8, factual=8)
def norm(s):
    return ' '.join(ud.normalize('NFKC',s).casefold().split())
assert len(set(map(norm,q+texts))) == 56
assert len(set(gold)) == 32
def grab(i, pattern):
    return re.search(pattern,q[i-1])[1]
def quoted(i, k):
    return re.findall('“([^”]+)”',q[i-1])[k]

# Derive independently from named fields, operations and constraints.
order = ['Lark','Ibis','Wren']
directions = ['north','east','south','west']
week = 'Monday Tuesday Wednesday Thursday Friday Saturday Sunday'.split()
a = [7,2,9,4]
boxes = {'red','blue','pink'} - {'red','blue'}
expected = [
    grab(1,r'Host: (\w+)'), 'cranes'[1::2], 96-7*2,
    directions[(directions.index('east')-1+2+1)%4],
    grab(5,r'Witness: (\w+)'), order[1], grab(7,r'(\w+) drew'),
    12*17-30, sum(range(5,23,4)), grab(10,r', (\w+),'),
    week[(week.index('Wednesday')+16)%7], quoted(12,0),
    'lilac'.replace('l','r',1), (52//4)**2, grab(15,r'Producer: (\w+)'),
    max('pearl','peach','peak'), quoted(17,1), 35*260//100,
    'yes' if any(quartz and not green and (not quartz or green)
                 for quartz in [True,False] for green in [True,False]) else 'no',
    grab(20,r'(\w+) as captain'), 43//6+43%6, quoted(22,1),
    76*3-61-68, ['key','coin','seal'][-1], grab(25,r'(\S+) arrived later'),
    len(range(0,60,14)), a[-2]*a[1], grab(28,r'(\w+-\w+)\?'),
    500-87*3, 'amber'.upper()[::-1], boxes.pop(), quoted(32,1)
]
assert len(expected)==32
for i,(value,answer) in enumerate(zip(expected,gold),1):
    assert str(value)==answer, i
prior = list((base.parent.parent/'recovery').rglob('*.tsv'))
if prior:
    corpus = '\n'.join(norm(f.read_text(encoding='utf8')) for f in prior)
    assert all(norm(x) not in corpus for x in q+texts)
    assert all(norm(a) not in corpus for cat,a in zip(c,gold) if cat=='names')
print('verified',len(q),'answers and',len(texts),'texts. Prior TSV files checked:',len(prior))
if opts.tokenizer:
    for group,rows in [('prompts',q),('answers',gold),('texts',texts)]:
        buf=subprocess.run(opts.tokenizer,input=('\n'.join(rows)+'\n').encode(),
                           stdout=subprocess.PIPE,check=True).stdout
        off=0
        lengths=[]
        for _ in rows:
            n,ok = struct.unpack_from('<ii',buf,off)
            assert ok and n>0
            off += 8+4*n
            lengths.append(n)
        assert off == len(buf)
        print(group,mean(lengths),max(lengths))
        if group=='answers':
            assert max(lengths)<=16
