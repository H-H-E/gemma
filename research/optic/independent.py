#!/usr/bin/env python3
"""Independent stdlib audit of OPTIC raw scores and storage.

python -B independent.py         # final published files only
python -B independent.py --live  # complete triples in work/, local task key

Nothing is written. No fitting, model calls, or imports from the scoring pipeline.
"""
import argparse
import base64
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import zlib


HERE = Path(__file__).resolve().parent
WORK, RES = HERE/'work', HERE/'results'
ARMS = ('ref','bridge','optic','tiered','frequency','restore','spread','small','micro')
OPTIONS = {'piqa':'AB', 'mmlu_redux':'ABCD', 'arc_challenge':'ABCD', 'boolq':'AB'}
N = 262144
RECORD_BYTES = 2866684087
EXPECTED = {'mcq':160, 'chat':32, 'loss':495}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t' if path.suffix=='.tsv' else ','))


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(path, digest):
    check(sha256(path.read_bytes()).hexdigest()==digest, f'Content changed: {path.name}')


def keys(live):
    for path in (HERE/'LOCK.sha256', HERE/'stress/SHA256SUMS'):
        for line in path.read_text().splitlines():
            sig, name = line.split()
            verify(path.parent/name, sig)
    tasks = HERE/'tasks'
    index = read(tasks/'index.tsv')
    manifest = load(tasks/'manifest.json')
    verify(tasks/'index.tsv', manifest['index_sha256'])
    if live:
        verify(tasks/'test.tsv', manifest['test_sha256'])
        labels = read(tasks/'test.tsv')
    else:
        labels = read(RES/'labels.csv')
    check(len(labels)==len(index)==160, 'Public panel length')
    check(len({r['id'] for r in index})==160, 'Repeated item')
    check([r['task'] for r in index]==[name for name in OPTIONS for _ in range(40)], 'Panel order')
    for j, (r,t) in enumerate(zip(labels,index)):
        check((r['task'],r['id'])==(t['task'],t['id']) and r['gold'] in OPTIONS[t['task']],
              'Gold key alignment')
        if live:
            check(sha256(r['prompt'].encode()).hexdigest()==t['sha256'], 'Prompt hash')
        else:
            check(int(r['doc'])==j, 'Gold key order')
        t['gold']=r['gold']
    for task, letters in OPTIONS.items():
        sample = [r['gold'] for r in index if r['task']==task]
        for n in (16,32,40):
            check(Counter(sample[:n])==dict.fromkeys(letters,n//len(letters)), 'Label balance')
    stress = HERE/'stress'
    prompts, texts = read(stress/'prompts.tsv'), read(stress/'texts.tsv')
    answers = {r['id']:r['gold'] for r in read(stress/'gold.tsv')}
    check(len(prompts)==len(answers)==32 and len(texts)==24, 'Stress panel length')
    for r in prompts:
        r['gold']=answers[r['id']]
    return index, prompts, texts


def storage(live, tags):
    recovery = HERE.parent/'recovery'
    reference = load(recovery/'results/control.json')
    bridge = load(recovery/'recipes/bridge.json')
    check(reference['verified'] and reference['bytes']==RECORD_BYTES, 'Packed reference')
    bridge_bytes = 1489526519 + 34*176*(21984-31389)
    check(bridge['package']['bytes']==bridge_bytes, 'Previous package total')
    sizes = {'ref':RECORD_BYTES, 'bridge':bridge_bytes}
    body = load(RES/'body.json')
    check(body['byte_verified'] and body['e2c']==1253980567, 'Shared E2C body')
    if live and set(tags).intersection(ARMS[2:]):
        check((WORK/'body.e2c').stat().st_size==body['e2c'], 'Local E2C size')
    specs = read(RES/'sizes.csv') + read(RES/'tier_sizes.csv')
    check({r['tag'] for r in specs}==set(ARMS[2:]) and len(specs)==7, 'Storage roster')
    for row in specs:
        tag = row['tag']
        cfg = load(HERE/'recipes'/(tag+'.json'))
        check(cfg['tag']==tag and cfg['sha256']==row['sha256'], 'Recipe identity')
        # OPLE stores a 32-byte header, a mean, 4*groups decoder columns,
        # groups of 256 four-dimensional codewords, and per-token addresses.
        if tag=='tiered':
            groups, addresses = 170, 136*N+(4+34)*110411
            ids, full, blocks = 24, 24, 24*35
        else:
            groups, addresses = 140, 140*N
            raw = zlib.decompress(base64.b64decode(cfg['masks'],validate=True))
            check(len(raw)==8*N, 'Packed mask length')
            counts = Counter()
            for value, in struct.iter_unpack('<Q',raw):
                check(value < (1<<35), 'Mask references non-existent layer')
                counts[value.bit_count()] += 1
            ids, full = N-counts[0], counts[35]
            blocks = sum(k*v for k,v in counts.items())
        q5_blocks = 35 + 35*4*groups + groups*4
        fixed = 32 + 176*q5_blocks + addresses
        extra = fixed + 12*ids + 176*blocks
        sizes[tag] = body['e2c'] + extra
        for key, amount in dict(body=body['e2c'],fixed=fixed,ids=ids,full=full,blocks=blocks,
                                sidecar=extra,bytes=sizes[tag]).items():
            check(int(row[key])==cfg[key]==amount, f'{tag}: {key} accounting')
        if live and tag in tags:
            check((WORK/(tag+'.ople')).stat().st_size==extra, f'{tag} on-disk sidecar')
    check(sizes['spread']<=RECORD_BYTES//2 and 40*sizes['small']<=19*RECORD_BYTES and
          sizes['micro']<=sizes['tiered'], 'Predeclared storage ceilings')
    return sizes


def complete(path, tag):
    for suffix,n in EXPECTED.items():
        f = path/f'{tag}.{suffix}.csv'
        if not f.is_file():
            return False
        b = f.read_bytes()
        if not b.endswith(b'\n') or b.count(b'\n')<n+1:
            return False
        check(b.count(b'\n')==n+1, f'{tag}: extra {suffix} row')
    return True


def evaluate(path, tag, inputs):
    index, prompts, texts = inputs
    def records(ext):
        return read(path/f'{tag}.{ext}.csv')
    right, predictions, losses = set(), [], []
    batch, occupied, total = 0, 0, 0
    for j,(r,t) in enumerate(zip(records('mcq'),index,strict=True)):
        letters = OPTIONS[t['task']]
        n = int(t['tokens'])+9
        if j and (j%8==0 or occupied+n>256):
            occupied = 0
            batch += 1
        occupied += n
        total += n
        check((int(r['doc']),int(r['n']),int(r['choices']),int(r['batch']))==
              (j,n,len(letters),batch), f'{tag}: multiple-choice input signature')
        scores = [float(r[k]) for k in 'abcd']
        check(all(math.isfinite(v) for v in scores), 'Non-finite choice score')
        allowed = scores[:len(letters)]
        peak = max(allowed)
        pred = letters[allowed.index(peak)]
        check(r['pred']==pred, f'{tag}: restricted argmax')
        if pred==t['gold']:
            right.add(j)
        predictions.append(pred)
        # Choice NLL conditions on the two or four permitted tokens.
        losses.append(peak-allowed[letters.index(t['gold'])]+math.log(math.fsum(
                      math.exp(v-peak) for v in allowed)))
    check(total==9596, 'Unexpected MCQ input size')
    passed, lengths = set(), []
    for j,(r,t) in enumerate(zip(records('chat'),prompts,strict=True)):
        g, stop, n = (int(r[k]) for k in ('generated','stopped','prompt_tokens'))
        check(int(r['doc'])==j and 0<n<=256 and 0<=g<=16 and stop==int(g<16), f'{tag}: chat signature')
        lengths.append(n)
        reply = bytes.fromhex(r['reply_hex']).decode('utf-8','replace').strip()
        if stop and reply==t['gold']:
            passed.add(j)
    signature, top, nll = [], [], []
    d, pos, prev = -1,0,2
    for r in records('loss'):
        doc, j, x, y, guess = (int(r[k]) for k in ('doc','pos','input','target','top'))
        if doc==d+1:
            d, pos, prev = doc, 0, 2
        check(0<=doc==d<len(texts) and j==pos<256 and x==prev and 0<=y<N and 0<=guess<N,
              f'{tag}: teacher-forcing signature')
        value = float(r['nll'])
        check(math.isfinite(value) and value>=0 and
              (value<=math.log(N)+1e-8 if y==guess else value>=math.log(2)-1e-8),
              f'{tag}: implausible token NLL')
        signature.append((d,j,x,y))
        nll.append(value)
        top.append(guess)
        pos, prev = j+1, y
    check(d==len(texts)-1 and len(nll)==495, 'Incomplete text set')
    return dict(right=right, predictions=predictions, choice_nll=math.fsum(losses)/len(losses),
                passed=passed, signature=(signature,lengths), top=top, nll=math.fsum(nll))


def capped(now, original):
    if min(original)==0:
        return None
    product = math.prod(min(1.0,x/y) for x,y in zip(now,original))
    return 100*product**(1/len(original))


def aggregate(tag, size, cur, ref, inputs):
    index, _, texts = inputs
    check(cur['signature']==ref['signature'], f'{tag}: mismatched text or chat inputs')
    wins, baseline = cur['right'], ref['right']
    counts, totals = {}, {}
    for task in OPTIONS:
        docs = {i for i,r in enumerate(index) if r['task']==task}
        counts[task] = len(docs & wins)
        totals[task] = len(docs & baseline)
    paid = len(wins & baseline)
    gain, loss = len(wins-baseline), len(baseline-wins)
    correct = len(wins)
    q = cur['passed']
    nbytes = sum(len(r['text'].encode('utf-8')) for r in texts)
    check(nbytes==2533, 'UTF-8 byte count')
    agreement = sum(a==b for a,b in zip(cur['top'],ref['top'],strict=True))
    metrics = dict(tag=tag, bytes=size, saving_pct=100*(RECORD_BYTES-size)/RECORD_BYTES,
                   correct=correct, accuracy=100*correct/len(index),
                   retention=capped(list(counts.values()),list(totals.values())),
                   raw_ratio=100*correct/len(baseline) if baseline else None,
                   kept=paid, kept_pct=100*paid/len(baseline) if baseline else None,
                   losses=loss, gains=gain, choice_nll=cur['choice_nll'],
                   chat=len(q), chat_lost=len(ref['passed']-q), chat_gained=len(q-ref['passed']),
                   bpb=cur['nll']/math.log(2)/nbytes, bpb_delta=100*(cur['nll']/ref['nll']-1),
                   ppl=math.exp(cur['nll']/len(cur['top'])), top_agree=100*agreement/len(cur['top']))
    check(correct==len(baseline)+gain-loss==paid+gain, 'Paired count consistency')
    flips = sum(x!=y for x,y in zip(cur['predictions'],ref['predictions'],strict=True))
    # Two-sided exact binomial test for equal wins/losses among discordant pairs.
    d = gain+loss
    p = sum(math.comb(d,i) for i in range(d+1) if min(i,d-i)<=min(gain,loss)) / (1<<d)
    detail = dict(correct_by_task=counts, letter_flips=flips, both_wrong_flips=flips-d,
                  nll_positions=len(cur['top']), text_bytes=nbytes, paired_p_vs_ref=p)
    return metrics, detail


def resample(inputs, runs):
    """Independent paired sensitivity check using the stdlib random generator.

    The seed and design match the protocol. A different generator can yield
    different percentile endpoints. This is separate from the exact comparisons.
    """
    from random import Random
    rng = Random(9683)
    indices = [[i for i,r in enumerate(inputs[0]) if r['task']==k] for k in OPTIONS]
    # Four independent 40-question draws. Reuse each draw across every model.
    correct = {tag: [[int(i in rec['right']) for i in panel] for panel in indices]
               for tag,rec in runs.items()}
    hist = {tag: [] for tag in runs}
    for _ in range(20000):
        ids = [rng.choices(range(40),k=40) for _ in indices]
        samples = {tag:[sum(map(flags.__getitem__,block)) for flags,block in zip(bytask,ids)]
                   for tag,bytask in correct.items()}
        if min(samples['ref'])>0:
            for tag,s in samples.items():
                hist[tag].append(capped(s,samples['ref']))
    def interval(seq):
        seq.sort()
        def quantile(p):
            i = p*(len(seq)-1)
            a, b = math.floor(i), math.ceil(i)
            return seq[a]+(i-a)*(seq[b]-seq[a])
        return [quantile(.025),quantile(.975)] if seq else None
    return {tag:interval(sample) for tag,sample in hist.items()}


def compare(scores, details):
    table = read(RES/'summary.csv')
    check(len(table)==len(ARMS) and {row['tag'] for row in table}==set(ARMS), 'Summary roster')
    for row in table:
        tag = row['tag']
        expected = dict(scores[tag])
        expected.update(details[tag]['correct_by_task'])
        # Percentile endpoints depend on the bootstrap generator.
        check(set(row)==set(expected)|{'low','high'}, 'Unexpected summary schema')
        for k, value in expected.items():
            if k=='tag':
                continue
            if value is None:
                same = row[k].lower() in ('','nan','undefined')
            elif isinstance(value,int):
                same = value==int(row[k])
            else:
                same = abs(float(row[k])-value) <= 0.000050001
            check(same, f'{tag} {k}: raw audit {value}, table {row[k]}')
        if expected['retention'] is not None:
            check(0 <= float(row['low']) <= float(row['high']) <= 100.00001, 'Interval bounds')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live', action='store_true', help='Use complete local triples, no table comparison')
    p.add_argument('--resample', action='store_true', help='Independent 20,000 paired bootstrap draws')
    args = p.parse_args()
    path = WORK if args.live else RES/'raw'
    tags = [t for t in ARMS if complete(path,t)]
    check('ref' in tags, 'Reference triple not complete')
    check(args.live or len(tags)==len(ARMS), 'Missing or unfinished raw files')
    inputs = keys(args.live)
    sizes = storage(args.live,tags)
    raw = {t:evaluate(path,t,inputs) for t in tags}
    scores, details = {}, {}
    for tag, run in raw.items():
        scores[tag], details[tag] = aggregate(tag,sizes[tag],run,raw['ref'],inputs)
    if not args.live:
        compare(scores,details)
    report = dict(mode='live' if args.live else 'published', complete=tags,
                  pending=[t for t in ARMS if t not in tags],
                  deterministic_summary_verified=not args.live, scores=scores, checks=details)
    if args.resample:
        report['paired_stdlib_bootstrap_95pct'] = resample(inputs,raw)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
