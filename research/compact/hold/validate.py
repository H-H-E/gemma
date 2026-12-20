"""Standalone validation of the frozen inputs. Uses the Python standard library only."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import io
import sys
import unicodedata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASES = [
    ('texts.tsv', ['category','id','text'], 12, '6ee68d681b25b96143b2cf2e3bc664cc6082ffcfbee7fd9b2d969d4822ac0ee7'),
    ('chat.tsv', ['category','id','gold','prompt'], 6, '3cfa475ca6789fabd0a88ef61bdc8f0b39dd3a85024459382ecf8f76fcb8b819')
]
CATEGORIES = ['general','code','names','math']

def read_case(name, fields, size, digest):
    raw = (HERE / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest, name
    assert raw.endswith(b'\n') and b'\r' not in raw
    lines = raw.decode('utf-8')
    assert all(row.count('\t') == len(fields)-1 for row in lines.splitlines())
    source = csv.DictReader(io.StringIO(lines), delimiter='\t', quoting=csv.QUOTE_NONE)
    assert source.fieldnames == fields
    rows = list(source)
    assert Counter(r['category'] for r in rows) == Counter({g:size for g in CATEGORIES})
    assert all(x and x.strip()==x for r in rows for x in r.values())
    return rows

def main():
    if not __debug__:
        sys.exit('Enable Python assertions.')
    assert (HERE/'SHA256SUMS').read_text()==''.join(f'{d}  {n}\n' for n,_,_,d in CASES)
    texts, chat = [read_case(*case) for case in CASES]
    inputs = [r['text'] for r in texts] + [r['prompt'] for r in chat]
    assert len({r['id'] for r in texts + chat}) == len(inputs) == 72
    assert len({s.casefold() for s in inputs}) == 72
    lengths = [len(r['text'].split()) for r in texts]
    assert 14 <= min(lengths) and max(lengths) <= 28
    names = [
        'Réka Szőke', 'Małgorzata Żak', 'Şule Gökçe', 'Anaïs Clément', 'Nguyễn Bảo Trâm',
        'Guðrún Þórsdóttir', 'ريم خليل', '陳曉月', '佐藤葵', '이서현', 'Дарья Соколова', 'कविता मेहता'
    ]
    for name, row in zip(names, [r for r in texts if r['category']=='names'], strict=True):
        assert row['text'].count(name) == 1
    def nonlatin(s):
        return any(c.isalpha() and 'LATIN' not in unicodedata.name(c,'') for c in s)
    assert sum(map(nonlatin,names)) == 6
    expected = {
        'general': ['otter','April','blue','pages','south','violin'],
        'code': [len([3,1,3,1]),[5,7,9][1],len([]),17%7,2**3,sum(range(4))],
        'math': [31-8,7*6,60//4,25-7,(8+14)//2,13-2+9]
    }
    for category, answers in expected.items():
        assert [r['gold'] for r in chat if r['category']==category] == list(map(str,answers))
    for r in chat:
        word=r['gold']
        assert len(word)<=8 and len(word.split())==1
        if r['category']=='names':
            assert r['prompt'].count(word)==1
            names.append(word)
    # Check the reports, earlier inputs and tabular outputs, excluding this study.
    if (ROOT/'reports').is_dir() and (ROOT/'results').is_dir():
        prior_files = [f for part in ['reports','results','research/english'] for f in
                       (ROOT/part).rglob('*') if f.suffix in {'.html','.csv','.json','.tsv'}]
        prior='\n'.join(f.read_text(encoding='utf-8') for f in prior_files)
        for sample in inputs + names:
            assert sample not in prior, 'Repeated literal input/name: '+sample
        print(f'No repeated full inputs or selected names in {len(prior_files)} older report and data files.')
    else:
        print('Earlier full checkout absent. Skipping overlap scan.')
    print(f'Validated {len(texts)} texts ({min(lengths)} to {max(lengths)} words) and {len(chat)} prompts.')

if __name__ == '__main__':
    main()
