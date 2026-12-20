#!/usr/bin/env python3
"""Pin sources, select a balanced short panel, or reproduce it from the index."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pyarrow.ipc as ipc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SRC = json.loads((HERE/'sources.json').read_text())
CACHE = HERE/'cache'
TASKS = ('piqa','mmlu_redux','arc_challenge','boolq')
CHOICES = dict(zip(TASKS, ('AB','ABCD','ABCD','AB')))
COUNT = 40


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fetch(key):
    path = CACHE/key
    spec = SRC['files'][key]
    if path.is_file():
        require(sha(path.read_bytes()) == spec['sha256'], 'Cache mismatch '+key)
        return
    for attempt in range(3):
        try:
            with urllib.request.urlopen(spec['url'], timeout=45) as f:
                data = f.read()
            require(sha(data) == spec['sha256'], 'Unexpected download '+key)
            path.write_bytes(data)
            return
        except OSError:
            if attempt == 2:
                raise


def inputs():
    with zipfile.ZipFile(CACHE/'pq_zip') as z:
        base = 'physicaliqa-train-dev/'
        examples = z.read(base+'dev.jsonl').splitlines()
        labels = z.read(base+'dev-labels.lst').splitlines()
        require(len(labels) == len(examples) == 1838, 'PIQA split')
        for j, (s, label) in enumerate(zip(examples, labels)):
            r = json.loads(s)
            yield 'piqa', j, 'Goal: '+r['goal'], [r['sol1'],r['sol2']], int(label), r['id']
    subjects = sorted(SRC['redux_subjects'], key=lambda s: sha(('optic-public-v1:'+s).encode()))
    require(len(set(subjects)) == 57, 'Subject frame')
    for subject in subjects[:12]:
        rows = ipc.open_stream(CACHE/(subject+'.arrow')).read_all().to_pylist()
        require(len(rows) == 100, 'Redux subject')
        for j, r in enumerate(rows):
            if r['error_type'] == 'ok' and len(r['choices']) == 4:
                yield 'mmlu_redux', j, r['question'], r['choices'], r['answer'], subject
    for j, r in enumerate(pq.read_table(CACHE/'arc').to_pylist()):
        if r['choices']['label'] == list('ABCD') and r['answerKey'] in 'ABCD':
            yield 'arc_challenge', j, r['question'], r['choices']['text'], 'ABCD'.index(r['answerKey']), r['id']
    for j, r in enumerate(pq.read_table(CACHE/'bool').to_pylist()):
        q = r['passage']+' Question: '+r['question'].strip().rstrip('?')+'?'
        yield 'boolq', j, q, ['Yes','No'], int(not r['answer']), 'validation'


def candidates():
    seen, ids = set(), set()
    for task, row, question, choices, correct, source in inputs():
        clean = lambda s: ' '.join(s.split())
        parts = [clean(question)] + [clean(c) for c in choices]
        if not all(parts) or len(set(parts[1:])) != len(choices):
            continue
        prompt = ' '.join([parts[0]]+[k+') '+v for k,v in zip(CHOICES[task],parts[1:])]
                          +['Answer with the letter only.'])
        if prompt in seen:
            continue
        seen.add(prompt)
        prefix = source if task == 'mmlu_redux' else task
        identifier = f'{prefix}-{row:04d}'
        require(identifier not in ids and len(choices) == len(CHOICES[task]) and
                0 <= correct < len(choices), 'Malformed candidate')
        ids.add(identifier)
        yield dict(task=task,id=identifier,prompt=prompt,gold=CHOICES[task][correct],
                   source=str(source),row=row,sha256=sha(prompt.encode()))


def lengths(rows, tool, source):
    data = ''.join(r['prompt']+'\n' for r in rows).encode()
    raw = subprocess.run([str(tool.resolve()),str(source.resolve())],input=data,
                         stdout=subprocess.PIPE, check=True).stdout
    at = 0
    for row in rows:
        n, ok = struct.unpack_from('<ii',raw,at)
        at += 8 + 4*n
        row['tokens'] = n if ok and n > 0 else 0
    require(at == len(raw), 'Tokenizer framing')


def choose(rows):
    seed = SRC['seed']
    out, stats = [], {}
    for task in TASKS:
        group = [r for r in rows if r['task']==task]
        letters = CHOICES[task]
        target = COUNT//len(letters)
        for limit in range(70,151,5):
            pool = {k: [r for r in group if r['gold']==k and 0 < r['tokens'] <= limit]
                    for k in letters}
            if min(map(len,pool.values())) >= target:
                break
        require(min(map(len,pool.values())) >= target,'Insufficient short inputs')
        for items in pool.values():
            items.sort(key=lambda r: sha(f"{seed}|{task}|sample|{r['id']}".encode()))
        selected = []
        for i in range(target):
            cycle = sorted(letters,key=lambda k: sha(f'{seed}|{task}|cycle|{i}|{k}'.encode()))
            selected.extend(pool[k][i] for k in cycle)
        ns = [r['tokens'] for r in selected]
        stats[task] = dict(filtered_source_rows=len(group),cap=limit,
                           eligible={k:len(v) for k,v in pool.items()},
                           selected=len(ns),min_tokens=min(ns),max_tokens=max(ns),
                           total_tokens=sum(ns))
        out.extend(selected)
    return out,stats


def tsv(rows, columns):
    # Keep prompts literal and unquoted, matching the line-oriented runner.
    lines = ['\t'.join(columns)]
    for r in rows:
        parts = [str(r[k]) for k in columns]
        require(all(s.strip()==s and s and '\t' not in s and len(s.splitlines())==1 for s in parts),
                'Bad TSV field')
        lines.append('\t'.join(parts))
    return ('\n'.join(lines)+'\n').encode()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tokenize',type=Path,help='vocabulary-only tokenizer executable')
    ap.add_argument('--gguf',type=Path,help='original Gemma E2B GGUF')
    ap.add_argument('--freeze',action='store_true',help='first creation only, never overwrite')
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch,SRC['files']))
    rows = list(candidates())
    idx = HERE/'index.tsv'
    meta = HERE/'manifest.json'
    columns = ['task','id','source','row','tokens','sha256']
    if a.gguf or a.tokenize:
        require(a.gguf and a.tokenize,'Pass both --gguf and --tokenize')
        lengths(rows,a.tokenize,a.gguf)
        chosen, stats = choose(rows)
    else:
        require(not a.freeze,'Freezing requires token counts')
        byid = {r['id']:r for r in rows}
        with idx.open() as f:
            chosen = [dict(byid[r['id']],tokens=int(r['tokens'])) for r in csv.DictReader(f,delimiter='\t')]
        stats = json.loads(meta.read_text())['tasks']
    index = tsv(chosen,columns)
    test = tsv(chosen,['task','id','prompt','gold'])
    manifest = dict(seed=SRC['seed'],tasks=stats, index_sha256=sha(index),test_sha256=sha(test),
                    sources_sha256=sha((HERE/'sources.json').read_bytes()))
    if a.freeze:
        require(not idx.exists() and not meta.exists(),'Already frozen')
        idx.write_bytes(index)
        meta.write_text(json.dumps(manifest,indent=2)+'\n')
    require(index == idx.read_bytes() and manifest == json.loads(meta.read_text()),'Rebuild mismatch')
    output = HERE/'test.tsv'
    if output.exists():
        require(output.read_bytes()==test, 'Local test.tsv differs from the frozen reconstruction')
    else:
        output.write_bytes(test)
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
