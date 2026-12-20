"""Offline post-generation integrity check. Never import into model selection."""
import csv
from collections import Counter
from pathlib import Path
import hashlib
import re
import unicodedata as ud

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CATEGORIES = ('general', 'code', 'math', 'names')
ORDER = {'texts': ('category', 'id', 'text'), 'prompts': ('category', 'id', 'prompt'),
         'gold': ('id', 'gold')}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(path, label):
    raw = (path / (label + '.tsv')).read_bytes()
    require(raw.endswith(b'\n') and b'\r' not in raw, 'Expected LF-terminated files')
    lines = raw.decode('utf-8').splitlines()
    require(len(lines) == (49 if label == 'texts' else 33), 'Unexpected line count')
    require(all(len(x.split('\t')) == len(ORDER[label]) for x in lines), 'Bad field count')
    require(ud.normalize('NFC', raw.decode()) == raw.decode(), 'Expected NFC')
    reader = csv.DictReader(lines, delimiter='\t')
    require(tuple(reader.fieldnames) == ORDER[label], 'Bad header')
    data = list(reader)
    require(all(x and x.strip() == x for row in data for x in row.values()), 'Bad field')
    return data


def clean(s):
    return ' '.join(re.findall(r'\w+', ud.normalize('NFKC', s).casefold()))


def main():
    prior = [ROOT / 'english' / 'examples.tsv']
    for folder in ('hold', 'confirm', 'bank'):
        candidates = list((ROOT / 'compact' / folder).glob('*.tsv'))
        require(bool(candidates), 'Run the validator from a full checkout')
        prior.extend(candidates)
    corpus = '\n'.join(p.read_text(encoding='utf-8') for p in prior)
    seen, normalized, names, ids = [], clean(corpus), [], set()
    for panel in ('blind1', 'blind2'):
        path = HERE.parent / panel
        files = (path / 'SHA256SUMS').read_text().splitlines()
        require(len(files) == 3, 'Bad checksum inventory')
        for line, label in zip(files, ORDER):
            digest, fname = line.split()
            require(fname == label + '.tsv', 'Bad checksum entry')
            require(hashlib.sha256((path / fname).read_bytes()).hexdigest() == digest,
                    'Changed panel')
        a, b, gold = (fields(path, label) for label in ORDER)
        for dataset, n, key in [(a, 12, 'text'), (b, 8, 'prompt')]:
            require(Counter(r['category'] for r in dataset) ==
                    Counter({c: n for c in CATEGORIES}), 'Category mismatch')
            for r in dataset:
                require(r['id'] not in ids, 'Duplicate ID')
                ids.add(r['id'])
                t = r[key]
                require(8 <= len(t.split()) <= 36, 'Review input length')
                require(clean(t) not in normalized and clean(t) not in seen,
                        'Repeated input')
                seen.append(clean(t))
                if r['category'] == 'names' and key == 'text':
                    name = ' '.join(w.strip('.,') for w in t.split() if not w.isascii())
                    require(name and name not in corpus, 'Repeated or missing passage name')
                    names.append(name)
        require([r['id'] for r in b] == [r['id'] for r in gold], 'Answer key order')
        for r, g in zip(b, gold):
            ans = g['gold']
            require(len(ans.split()) == 1 and len(ans) <= 14, 'Check answer shape')
            if r['category'] == 'names':
                require(not ans.isascii() and ans not in corpus and
                        r['prompt'].count(ans) == 1, 'Unexpected name')
                names.append(ans)
        math = ([52//4, 5*3 + 2*4, (24+36)//2, 60+10-35, (12+17+25)//3,
                 49*2//7, 90-87, 1000//5] if panel == 'blind1' else
                [int((9*9+12*12)**.5), 148//4, 2+7, 7+1, 360*20//60,
                 sorted([18,4,7,30,11])[2], 6*20//8, (19-3)//2])
        code = (['planet'[1:4], len({4,4,7,9,9}), 'DISTINCT', 'push',
                 'aabbaba'.count('b'), all([True,False,True]), 'csv', max([-8,2,14,5])]
                if panel == 'blind1' else ['bread'.replace('b','t'), int('1F',16),
                (10,20,30,40).index(30), 'ul', 'false', 'break', 'a', 'notebook'.find('book')])
        for c, values in [('math', math), ('code', code)]:
            require([x['gold'] for r,x in zip(b,gold) if r['category'] == c]
                    == list(map(str, values)), 'Check answer key')
    require(len(set(names)) == 40, 'Repeated complete name')
    print('Two frozen panels verified. 96 texts, 64 prompts, 40 distinct names.')


if __name__ == '__main__':
    main()
