#!/usr/bin/env python3
"""Check the public index offline. If generated, validate the full local input too."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
TYPES = {'piqa':'AB', 'mmlu_redux':'ABCD', 'arc_challenge':'ABCD', 'boolq':'AB'}
TEST = 'b01de46a5fd0a4defaa49876191a8da8d8944d1838a0a65e3b8d671188110386'
INDEX = '75a873b62b71643425c42a7d329a39a98bf9cec5d47d3c646a260acdc54ce4c5'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256((HERE/path).read_bytes()).hexdigest()


def read(name, columns):
    lines = (HERE/name).read_text(encoding='utf-8').splitlines()
    parts = [s.split('\t') for s in lines]
    require(len(parts)==161 and parts[0]==columns, 'Header or row count')
    require(all(len(line)==len(columns) and all(s and s==s.strip() for s in line)
                for line in parts), 'Field count or spaces')
    require(list(csv.reader(lines, delimiter='\t'))==parts, 'CSV and raw TSV disagreement')
    return [dict(zip(columns,r)) for r in parts[1:]]


def main():
    manifest = json.loads((HERE/'manifest.json').read_text())
    require(digest('sources.json')==manifest['sources_sha256'], 'Source record changed')
    require(digest('index.tsv')==INDEX==manifest['index_sha256'], 'Index changed')
    require(manifest['test_sha256']==TEST, 'Expected test digest changed')
    rows = read('index.tsv',['task','id','source','row','tokens','sha256'])
    require([r['task'] for r in rows] == [t for t in TYPES for _ in range(40)], 'Task order')
    for key in ('id','sha256'):
        require(len({r[key] for r in rows})==160, 'Repeated ID or prompt')
    for task in TYPES:
        ns = [int(r['tokens']) for r in rows if r['task']==task]
        stats = manifest['tasks'][task]
        require(len(ns)==stats['selected']==40 and 0 < min(ns)==stats['min_tokens']
                and max(ns)==stats['max_tokens'] <= 70 and sum(ns)==stats['total_tokens'],
                'Token accounting')
    print('Index verified. 160 distinct prompts across four tasks.')
    if not (HERE/'test.tsv').exists():
        print('Prompt and label checks skipped. Run prepare.py to rebuild local inputs.')
        return
    require(digest('test.tsv')==TEST, 'Local file changed')
    data = read('test.tsv',['task','id','prompt','gold'])
    for item, ref in zip(data,rows):
        require((item['id'],item['task'])==(ref['id'],ref['task']), 'Index alignment')
        require(sha256(item['prompt'].encode()).hexdigest()==ref['sha256'], 'Prompt changed')
        require(item['prompt'].endswith(' Answer with the letter only.'), 'Answer format')
        require(all(f' {k}) ' in item['prompt'] for k in TYPES[item['task']]), 'Choice label')
    for task, letters in TYPES.items():
        gold = [r['gold'] for r in data if r['task']==task]
        for n in (16,32,40):
            require(Counter(gold[:n])==dict.fromkeys(letters,n//len(letters)), 'Label balance')
    print('Local test verified. All 16, 32 and 40 item prefixes are balanced.')


if __name__=='__main__':
    main()
