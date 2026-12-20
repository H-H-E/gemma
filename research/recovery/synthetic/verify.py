"""Read the generated TSVs as data. Test task semantics independently of the generators."""
from collections import Counter
import csv
import hashlib
from pathlib import Path
import re
from generate import CATS, PEOPLE, PLACES, OBJECTS, SUBJECTS, TERMS, FIELDS, ITEMS, FACTS

ROOT=Path(__file__).resolve().parent


def solution(p):
    m=re.fullmatch
    if x:=m(r"Sender (.+) wrote to recipient (.+)\. Copy only the sender's exact name\.",p):return x[1]
    if x:=m(r"Editor (.+) approved a sketch by (.+)\. Return only the artist's name, preserving spelling\.",p):return x[2]
    if x:=m(r"A parcel went from (.+) to (.+)\. Copy the destination exactly and nothing else\.",p):return x[2]
    if x:=m(r"The first visitor was (.+)\. The second was (.+)\. Repeat just the second name exactly\.",p):return x[2]
    if x:=m(r"Study card: (\w+) → (\w+), (\w+) → (\w+)\. Which label follows (\w+)\? Reply with one word\.",p):
        assert x[2]!=x[4]
        return {x[1]:x[2],x[3]:x[4]}[x[5]]
    if x:=m(r"The list pairs (\w+) with (\w+) and (\w+) with (\w+)\. Which word belongs with (\w+)\? One word only\.",p):
        assert x[2]!=x[4]
        return {x[1]:x[2],x[3]:x[4]}[x[5]]
    if x:=m(r"Glossary entries are (\w+) and (\w+)\. Copy the alphabetically earlier entry\. Give just that word\.",p):
        return sorted([x[1],x[2]])[0]
    if x:=m(r".+ divides (\d+) \S+ equally between (\d+) tables\. How many per table\? Digits only\.",p):
        q,rem=divmod(int(x[1]),int(x[2]))
        assert not rem
        return str(q)
    if x:=m(r"A box has (\d+) \S+\. Add (\d+) then remove (\d+)\. How many remain\? Answer in digits only\.",p):
        return str(sum([int(x[1]),int(x[2]),-int(x[3])]))
    if x:=m(r"A rectangle has sides (\d+) cm and (\d+) cm\. What is its area in square centimetres\? Digits only\.",p):
        return str(int(x[2])*int(x[1]))
    if x:=m(r"I double (\d+) then subtract (\d+)\. What is the result\? Give only the integer\.",p):
        return str(int(x[1])+int(x[1])-int(x[2]))
    if x:=m(r"What integer does Python return for len\('(\w+)'\)\? Count underscores too\. Reply with digits only\.",p):
        return str(sum(1 for _ in x[1]))
    if x:=m(r"Python sets (\w+) = (\d+) and (\w+) = (\d+)\. Evaluate (\w+) % (\w+)\. Give only the integer\.",p):
        env={x[1]:int(x[2]),x[3]:int(x[4])}
        return str(divmod(env[x[5]],env[x[6]])[1])
    if x:=m(r"In Python, what does '(\w+)'\.lower\(\) return\? Give just the string without quotes\.",p):
        assert x[1].isascii()
        return x[1].casefold()
    if x:=m(r"In Python, what is the first character of '(\w+)'\? Give only that character with matching case\.",p):
        return next(iter(x[1]))
    if x:=m(r"Python assigns (\w+) = (\d+)\. What is (\w+) // (\d+)\? Reply with the integer only\.",p):
        assert x[1]==x[3]
        return str(divmod(int(x[2]),int(x[4]))[0])
    raise AssertionError(p)


def verify_math(p):
    ns=list(map(int,re.findall(r'\b[0-9]+\b',p)))
    if p.startswith('The kiosk'):assert ns[2]-ns[1]==ns[0]
    elif p.startswith('A volunteer'):assert ns[2]*ns[1]==ns[0]
    elif p.startswith('The warehouse'):assert ns[2]+ns[1]==ns[0]
    elif p.startswith('The clerk'):assert ns[2]//ns[0]==ns[1] and ns[2]%ns[0]==0
    elif p.startswith('Of the '):assert (ns[0]-ns[2])*ns[1]==ns[0]
    elif p.startswith('The rectangle'):assert ns[0]+ns[1]==ns[2]/2
    elif p.startswith('Starting with '):assert ns[3]+ns[1]*ns[2]==ns[0]
    elif p.startswith('Placing '):assert ns[2]==ns[0]*ns[1]
    else:raise AssertionError(p)


def validate():
    for v in PEOPLE,PLACES,OBJECTS,SUBJECTS,TERMS,FIELDS,ITEMS:
        assert not set(v[0]).intersection(v[1])
    # Named chart entries, distinct from text tokens common to English.
    train,dev=({pair.split()[0] for table in tables for pair in table.split('|')} for tables in FACTS)
    assert not train.intersection(dev)
    hashes=dict(line.strip().split()[::-1] for line in (ROOT/'SHA256SUMS').read_text().splitlines())
    seen=set()
    inline=external=problems=0
    for split,n in (('train',500),('dev',40),('train_chat',40)):
        fname=split+'.tsv'
        path=ROOT/fname
        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[fname]
        with path.open(encoding='utf8',newline='') as f:
            data=list(csv.DictReader(f,delimiter='\t'))
        assert Counter(x['category'] for x in data)=={c:n for c in CATS}
        assert len({x['id'] for x in data})==4*n
        lengths=[]
        for x in data:
            p=x.get('text',x.get('prompt'))
            assert all(k and k.strip()==k and not re.search('[\t\n\r]',k) for k in x.values())
            lengths.append(len(p.split()))
            if split=='train_chat':
                external+=1
                assert solution(p)==x['gold']
            elif ' Answer: ' in p:
                p,ans=p.rsplit(' Answer: ',1)
                inline+=1
                assert split=='train' and solution(p)==ans
            elif x['category']=='math':
                verify_math(p)
                problems+=1
            elif x['category']=='code' and p.startswith('In Python, calling '):
                a,b,c,d=re.findall("'([^']+)'",p)
                assert a.upper()==b and c.lower()==d
            assert p not in seen
            seen.add(p)
        assert min(lengths)>=12 and max(lengths)<=26
        print(f'{fname}: {len(data)} balanced lines, {min(lengths)}–{max(lengths)} whitespace words')
    assert inline==200 and external==160 and problems==490
    print(f'{inline+external} independently checked answers and {problems} arithmetic narratives. All checks passed.')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    validate()
