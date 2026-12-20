#!/usr/bin/env python3
"""Offline audit for the disjoint OPTIC tests. No model, numeric package or scorer import.

--pooled reads only original and replication files. Default also requires the
complete third test. Capped retention is computed from pooled correct counts,
never from a mean of panel percentages. Bootstrap limits receive range checks
only. Paired counts and two-sided exact binomial tests use the raw predictions.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RES = ROOT/'results'
TASKS = {'piqa':'AB', 'mmlu_redux':'ABCD', 'arc_challenge':'ABCD', 'boolq':'AB'}
COMMON = ('ref','optic','tiered','spread','bridge','micro')
FOLLOW = ('ref','optic','tiered','restore','tier_restore')
CONTROL = 2866684087


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t' if path.suffix=='.tsv' else ','))


def obj(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked(path):
    for line in (ROOT/path).read_text().splitlines():
        expected, name = line.split()
        require(digest(ROOT/name)==expected, 'Frozen input changed: '+name)


def panel_indexes(pooled):
    specs = [('tasks/index.tsv','tasks/manifest.json'), ('tasks/replication.tsv','tasks/replication.json')]
    if not pooled:
        specs.append(('third/index.tsv','third/manifest.json'))
    ids, hashes, origins, panels = set(), set(), set(), []
    for name, metadata in specs:
        info = obj(ROOT/metadata)
        require(digest(ROOT/name)==info['index_sha256'], 'Changed index: '+name)
        index = table(ROOT/name)
        require(len(index)==160 and [x['task'] for x in index]==[t for t in TASKS for _ in range(40)],
                'Task order or length')
        for row in index:
            k, h = row['id'], row['sha256']
            source = (row['task'], row['source'] if row['task']=='mmlu_redux' else '', int(row['row']))
            require(k and len(h)==64 and len(bytes.fromhex(h))==32, 'Malformed index')
            require(k not in ids and h not in hashes and source not in origins,
                    'Repeated ID, prompt hash or source row')
            ids.add(k)
            hashes.add(h)
            origins.add(source)
        for task in TASKS:
            ns = [int(r['tokens']) for r in index if r['task']==task]
            require(min(ns)>0 and max(ns)<=70 and sum(ns)==info['tasks'][task]['total_tokens'],
                    'Length manifest mismatch')
        panels.append(index)
    return panels


def answers(index, path, keys, roster):
    labels = table(keys)
    require(len(labels)==len(index), 'Label count')
    correct_key, signatures = {}, []
    current_batch, used = 0, 0
    for i,(y,item) in enumerate(zip(labels,index)):
        k, task = item['id'], item['task']
        require(int(y['doc'])==i and y['task']==task and y['id']==k and y['gold'] in TASKS[task],
                'Question key misalignment')
        correct_key[k] = y['gold']
        n = 9+int(item['tokens'])
        if i and (i%8==0 or used+n>256):
            current_batch += 1
            used = 0
        used += n
        signatures.append((i,n,len(TASKS[task]),current_batch))
    for task, letters in TASKS.items():
        values = [y['gold'] for y in labels if y['task']==task]
        for n in (16,32,40):
            require(Counter(values[:n])==dict.fromkeys(letters,n//len(letters)), 'Gold imbalance')
    right = {}
    for tag in roster:
        records = table(path/(tag+'.mcq.csv'))
        require(len(records)==len(index), 'Truncated scores: '+tag)
        successes = set()
        for item, sig, row in zip(index,signatures,records):
            require(tuple(int(row[k]) for k in ('doc','n','choices','batch'))==sig,
                    'Prompt or batch mismatch: '+tag)
            raw = {letter:float(row[letter.lower()]) for letter in 'ABCD'}
            require(all(math.isfinite(x) for x in raw.values()), 'Non-finite letter logit')
            winner = max(TASKS[item['task']], key=raw.get)
            require(winner==row['pred'], 'Invalid forced choice: '+tag)
            if winner==correct_key[item['id']]:
                successes.add(item['id'])
        right[tag]=successes
    return right


def metrics(index, correct):
    target = correct['ref']
    masks = {task:{r['id'] for r in index if r['task']==task} for task in TASKS}
    ref = {k:len(v & target) for k,v in masks.items()}
    require(min(ref.values())>0, 'Capped retention is undefined')
    n = len(index)
    out = {}
    for tag, wins in correct.items():
        totals = {k:len(v & wins) for k,v in masks.items()}
        factors = [min(totals[k],ref[k])/ref[k] for k in TASKS]
        retention = 100*math.sqrt(math.sqrt(math.prod(factors)))
        kept = len(target & wins)
        out[tag] = dict(**totals,n=n,correct=len(wins),accuracy=100*len(wins)/n,retention=retention,
                        kept=kept,kept_pct=100*kept/len(target),losses=len(target-wins),
                        gains=len(wins-target),raw_ratio=100*len(wins)/len(target))
    return out


def compare(actual, expected, label):
    for k,v in expected.items():
        require(k in actual, label+' missing '+k)
        value = float(actual[k])
        error = 0 if isinstance(v,int) else (5.01e-8 if k=='p_two_sided' else 5.01e-6)
        require(abs(value-v)<=error, f'{label} {k}: expected {v}, saw {value}')
    lo = -100 if 'candidate' in actual else 0
    require(lo <= float(actual['low']) <= float(actual['high']) <= 100, label+' interval bounds')


def check_rows(rows, expected, label, omit=()):
    require(Counter(r['tag'] for r in rows)==dict.fromkeys(expected,1), label+' model roster')
    for row in rows:
        tag = row['tag']
        compare(row,{k:v for k,v in expected[tag].items() if k not in omit},label+'/'+tag)


def pairs(records, correct, scores, n, gap_key):
    checked = set()
    for r in records:
        a,b = r['candidate'], r['comparator']
        require(a!=b and (a,b) not in checked,'Duplicate or invalid pair')
        win = len(correct[a]-correct[b])
        lose = len(correct[b]-correct[a])
        trials, distance = win+lose, abs(win-lose)
        p = sum(math.comb(trials,i) for i in range(trials+1)
                if abs(2*i-trials)>=distance)/(2**trials)
        wanted = dict(wins=win,losses=lose,p_two_sided=p,
                      retention_gap=scores[a]['retention']-scores[b]['retention'])
        wanted[gap_key] = 100*(win-lose)/n
        compare(r,wanted,a+'/'+b)
        checked.add((a,b))
    return checked


def followup_size():
    m = obj(ROOT/'third/model.json')
    # One 32-byte header. Each of the 170 codebooks has 256 width-four
    # entries. Restored rows need only an ID and 35 Q5_K blocks.
    full, high = m['ids'], m['active_extra']
    require(full==22538 and high==90722, 'Tiered selection counts')
    dictionary = 176*(35+35*4*170+170*4)
    bytes_side = 32+dictionary+full*(4+35*176)+(262144-full)*136+high*(4+34)
    body = obj(RES/'body.json')['e2c']
    require(bytes_side==m['sidecar'] and body==m['body'] and body+bytes_side==m['bytes'],
            'Follow-up package accounting')
    return body+bytes_side


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pooled',action='store_true',help='Only the first two panels')
    args = parser.parse_args()
    locked('LOCK.sha256')
    locked('SECOND.sha256')
    if not args.pooled:
        locked('third/lock.sha256')
    idx = panel_indexes(args.pooled)
    first = answers(idx[0],RES/'raw',RES/'labels.csv',COMMON)
    second = answers(idx[1],RES/'second',RES/'second/labels.csv',COMMON)
    merged = {k:first[k]|second[k] for k in COMMON}
    report = dict(distinct_ids_and_hashes=sum(map(len,idx)), bootstrap_bounds_only=True)
    records = table(RES/'replication.csv')
    pair_table = table(RES/'replication_pairs.csv')
    require(len(records)==12 and len(pair_table)==16, 'Replication table size')
    for key, panel, right in [('replication',idx[1],second),('pooled',idx[0]+idx[1],merged)]:
        stats = metrics(panel,right)
        check_rows([r for r in records if r['panel']==key],stats,key)
        got = pairs([r for r in pair_table if r['panel']==key],right,stats,len(panel),'acc_gap')
        require(got=={(a,b) for a in ('spread','micro') for b in ('optic','tiered','bridge','ref')},
                'Replication comparison roster')
        report[key] = stats
    if not args.pooled:
        folder = RES/'third'
        last = answers(idx[2],folder,folder/'labels.csv',FOLLOW)
        stats = metrics(idx[2],last)
        sizes = {tag:obj(ROOT/'recipes'/f'{tag}.json')['bytes'] for tag in ('optic','tiered','restore')}
        sizes.update(ref=CONTROL,tier_restore=followup_size())
        for tag,v in stats.items():
            v.update(bytes=sizes[tag],saving_pct=100*(CONTROL-sizes[tag])/CONTROL)
        check_rows(table(folder/'summary.csv'), stats, 'third', ('raw_ratio','n'))
        if (folder/'pairs.csv').is_file():
            pairs(table(folder/'pairs.csv'),last,stats,len(idx[2]),'accuracy_gap')
        report['third'] = stats
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
