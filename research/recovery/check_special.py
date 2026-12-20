#!/usr/bin/env python3
"""Independent, standard-library audit of specialist recovery and collateral damage.

Default: check published raw and summary CSVs. --raw skips summary comparison.
With local work files use --hidden to replay each Q4_K update from the saved
first-reply state. --source Q4_0.gguf checks the original tied head and label IDs.
Neither option runs the model or imports training or scoring helpers.
"""
import argparse
import base64
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import struct


ROOT = Path(__file__).resolve().parent
RESULTS, DATA, WORK = ROOT/'results/specialist', ROOT/'specialist', ROOT/'work'
LOCK = '1f1c2eae7332775e17d5c5f2d472d4b86344db7cb8609ec4f63dcd855c608517'
WORDS, LABELS = ('one', 'two', 'three', 'four'), (811, 13498, 19891, 19025)
HEADS = ('syllables', 'guarded')
D = 1536


def require(ok, what):
    if not ok:
        raise ValueError(what)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t' if path.suffix == '.tsv' else ','))


def meta(path):
    return json.loads(path.read_text(encoding='utf-8'))


def manifest(folder, required):
    sums = folder/'SHA256SUMS'
    require(sums.is_file(), f'No data lock in {folder}')
    checks = {name: sig for sig, name in (line.split() for line in sums.read_text().splitlines())}
    require(required <= checks.keys(), f'Incomplete lock in {folder}')
    for name, sig in checks.items():
        require(digest((folder/name).read_bytes()) == sig, f'Checksum: {name}')


def load_group(name):
    if name in ('exam', 'rep'):
        base, controls = (DATA, 'test-controls.tsv') if name == 'exam' else (DATA/'replication', 'controls.tsv')
        manifest(base, {'test.tsv', controls})
        test, ctrl = read(base/'test.tsv'), read(base/controls)
        require(test and ctrl and all(r['category'] == 'syllables' for r in test)
                and all(r['category'] == 'control' for r in ctrl), 'Category assignment')
        if (base/'selected.dict').is_file():
            counts = defaultdict(set)
            for line in (base/'selected.dict').read_text().splitlines():
                word, *sounds = line.partition('#')[0].split()
                counts[word.partition('(')[0].casefold()].add(sum(s[-1] in '012' for s in sounds))
            for r in test:
                require(counts[r['word'].casefold()] == {WORDS.index(r['gold'])+1}, 'Pronunciation label')
        return test+ctrl
    if name == 'seen':
        return read(ROOT.parent/'compact/confirm/chat.tsv')
    require(name == 'other', 'Unknown panel')
    questions = []
    for g in ('blind1', 'blind2'):
        manifest(ROOT/g, {'prompts.tsv', 'gold.tsv'})
        gold = {r['id']: r['gold'] for r in read(ROOT/g/'gold.tsv')}
        for r in read(ROOT/g/'prompts.tsv'):
            r.update(gold=gold[r['id']], id=g+'-'+r['id'])
            questions.append(r)
    return questions


def source_check(source):
    # This particular GGUF has a ~15.8 MB header, with no separate output.weight.
    with source.open('rb') as f:
        data = f.read(15819776)
    require(data[:4] == b'GGUF', 'Source format')
    def key(word):
        return struct.pack('<Q', len(word))+word
    lookup = key(b'token_embd.weight')
    offset = data.index(lookup)+len(lookup)
    require(struct.unpack_from('<IQQI', data, offset) == (2, D, 262144, 12)
            and key(b'output.weight') not in data, 'Expected tied Q4_K head')
    lookup = key(b'tokenizer.ggml.tokens')
    offset = data.index(lookup)+len(lookup)
    require(struct.unpack_from('<IIQ', data, offset) == (9, 8, 262144), 'Vocabulary layout')
    offset += 16
    for i in range(max(LABELS)+1):
        n, = struct.unpack_from('<Q', data, offset)
        offset += 8
        if i in LABELS:
            require(data[offset:offset+n] == WORDS[LABELS.index(i)].encode(), 'Label ID')
        offset += n


def decode_q4k(blob):
    # ggml-quants.c, get_scale_min_k4 and dequantize_row_q4_K. Every 256
    # coefficients use 128 packed data bytes, 12 scale bytes and two float16s.
    require(len(blob) == 4*(D//256)*144, 'Q4_K payload size')
    out = []
    for d, m, scales, q in struct.iter_unpack('<ee12s128s', blob):
        for g in range(8):
            if g < 4:
                scale, bias = scales[g] & 63, scales[g+4] & 63
            else:
                scale = (scales[g+4] & 15) + 16*(scales[g-4] >> 6)
                bias = (scales[g+4] >> 4) + 16*(scales[g] >> 6)
            for j in range(32):
                code = (q[32*(g//2)+j] >> (4*(g%2))) & 15
                out.append(d*scale*code - m*bias)
    require(len(out) == 4*D and all(map(math.isfinite, out)), 'Invalid adapter coefficients')
    return [out[i:i+D] for i in range(0, len(out), D)]


def load_adapter(name, hidden):
    recipe = meta(ROOT/'recipes'/f'{name}.json')
    data = base64.b64decode(recipe['adapter_base64'], validate=True)
    header = struct.unpack_from('<8s4i', data)
    require(header == (b'SYLRANK4', *LABELS) and tuple(recipe['keys']) == LABELS and
            tuple(recipe['label_words']) == WORDS and recipe['format'] == 'Q4_K'
            and recipe['rank'] == 4 and len(data) == recipe['bytes'] == 3480
            and digest(data) == recipe['sha256'], f'{name} encoding')
    if hidden:
        require((WORK/f'{name}.q4').read_bytes() == data, 'Runtime adapter differs from recipe')
    candidates = [{k: float(v) for k, v in r.items()} for r in read(RESULTS/'validation.csv')]
    def priority(row):
        nll, rms = row['val_proxy_nll'], row['reserve_logit_rms']
        return (-row['val_correct'], nll, rms) if name == 'syllables' else (-row['val_correct'], rms, nll)
    require(candidates[0] == recipe['identity'] and min(candidates[1:], key=priority) ==
            candidates[recipe['k']] == recipe['selected'], 'Validation selection')
    return decode_q4k(data[24:])


def logged(path, questions):
    records = read(path)
    want = 'doc,n,t0,t1,t2,t3,z0,z1,z2,z3,other,top,steps,stopped,reply_hex'.split(',')
    require(len(records) == len(questions) and list(records[0]) == want, f'{path.name} header/count')
    for i, (r, question) in enumerate(zip(records, questions)):
        require(tuple(int(r[f't{j}']) for j in range(4)) == LABELS, 'Label IDs')
        r['scores'] = [float(r[f'z{j}']) for j in range(4)]
        r['best_other'] = float(r['other'])
        require(all(-30 <= s <= 30 for s in r['scores']+[r['best_other']]), 'Logit cap')
        top = int(r['top'])
        val = r['scores'][LABELS.index(top)] if top in LABELS else r['best_other']
        require(0 <= top < 262144 and val >= max(r['scores']+[r['best_other']])-1e-7, 'First token')
        n, steps, stopped = (int(r[k]) for k in ('n', 'steps', 'stopped'))
        require(0 < n <= 256 and int(r['doc']) == i and 0 <= steps <= 16 and
                stopped == int(steps < 16), 'Order or stop flag')
        reply = bytes.fromhex(r['reply_hex']).decode('utf-8', 'replace')
        if top in LABELS:
            require(reply.startswith(WORDS[LABELS.index(top)]), 'First token vs response')
        r['answer'] = (reply.strip(), stopped)
        r['right'] = bool(stopped) and reply.strip() == question['gold']
    return records


def residuals(h, factors):
    return [math.fsum(a*b for a,b in zip(h, row)) for row in factors]


def update(scores, correction):
    return [30*math.tanh(math.atanh(max(-.99999999, min(.99999999, z/30))) + u/30)
            for z, u in zip(scores, correction)]


def replay(name, head, base, result, factors):
    raw = (WORK/f'{name}_lean.hidden').read_bytes()
    require(raw == (WORK/f'{name}_{head}.hidden').read_bytes() and len(raw) == len(base)*D*4,
            'Hidden states must agree before first response')
    worst = 0.
    for h, x, y in zip(struct.iter_unpack(f'<{D}f', raw), base, result):
        scores = update(x['scores'], residuals(h, factors))
        worst = max(worst, max(abs(a-b) for a,b in zip(scores, y['scores'])))
    require(worst < 1e-5, f'{name}/{head} logit replay difference {worst}')
    return worst


def tune_check(head, factors):
    questions = read(DATA/'train.tsv') + read(DATA/'val.tsv')
    records = logged(RESULTS/'tune.csv', questions)
    hidden = (WORK/'tune.hidden').read_bytes()
    require(len(hidden) == D*4*len(questions) and len(questions) == 80, 'Tuning states')
    scores = []
    for h, x, q in zip(struct.iter_unpack(f'<{D}f', hidden), records, questions):
        y = WORDS.index(q['gold'])
        z = update(x['scores'], residuals(h, factors)) + [x['best_other']]
        nll = math.log(math.fsum(math.exp(v-z[y]) for v in z))
        scores.append((int(z.index(max(z)) == y), nll))
    selected = meta(ROOT/'recipes'/f'{head}.json')['selected']
    for subset, k in ((scores[:64], 'train'), (scores[64:], 'val')):
        require(sum(x for x, _ in subset) == selected[k+'_correct'] and
                abs(math.fsum(n for _,n in subset)/len(subset)-selected[k+'_proxy_nll']) < 1e-6,
                'Validation proxy mismatch')


def statistics(name, category, tag, runs, indices):
    good = {k: {i for i in indices if rows[i]['right']} for k, rows in runs.items()}
    damaged = good['orig'] - good['lean'] if 'orig' in good else None
    gained = good[tag] - good['lean']
    lost = good['lean'] - good[tag]
    different = sum(runs[tag][i]['answer'] != runs['lean'][i]['answer'] for i in indices)
    n, threshold = len(gained | lost), min(len(gained), len(lost))
    # Count both tails directly (the central binomial mass is counted only once).
    prob = sum(math.comb(n, i) for i in range(n+1) if min(i, n-i) <= threshold) / (2**n)
    return dict(group=name, category=category, tag=tag, correct=len(good[tag]), n=len(indices),
                vs_lean_lost=len(lost), vs_lean_gained=len(gained), replies_changed=different,
                mcnemar_exact=round(prob, 6),
                baseline_lost_by_pruning=len(damaged) if damaged is not None else '',
                correct_of_those=len(damaged & good[tag]) if damaged is not None else '')


def audit(name, weights, hidden, raw):
    data = load_group(name)
    if name == 'rep':
        path = RESULTS/'rep_frozen.json'
        require(digest(path.read_bytes()) == '63ad0f25fb2fe347c661b96c183f7780bcaf9729632e68ded5c9b07458f82ddf',
                'Replication snapshot changed')
        for filename, sig in meta(path).items():
            blob = (''.join(r['prompt']+'\n' for r in data).encode() if filename == 'work/rep.prompts'
                    else (ROOT/filename).read_bytes())
            require(digest(blob) == sig, 'Replication lock mismatch')
        initial = [r for key in ('train', 'val', 'test') for r in read(DATA/f'{key}.tsv')]
        seen = {r['word'].casefold() for r in initial}
        new = [r['word'].casefold() for r in data if r['category'] == 'syllables']
        require(len(set(new)) == len(new) == 96 and not (seen & set(new)), 'Target overlap')
    require(len({r['id'] for r in data}) == len(data) == len({r['prompt'] for r in data}),
            'Duplicate ID or prompt')
    prompts = WORK/f'{name}.prompts'
    if prompts.is_file():
        require(prompts.read_text(encoding='utf-8').splitlines() == [r['prompt'] for r in data],
                'Prompt order')
    tags = (['orig'] if name != 'other' else []) + ['lean', *HEADS]
    runs = {tag: logged(RESULTS/f'{name}_{tag}.csv', data) for tag in tags}
    replay_error, scores, answers = {}, [], []
    for tag, records in runs.items():
        for i, (r, b, question) in enumerate(zip(records, runs['lean'], data)):
            require(r['n'] == b['n'], 'Prompt token count changed')
            if tag in HEADS:
                require(abs(r['best_other'] - b['best_other']) < 1e-4, 'Non-target maximum changed')
                if r['top'] == b['top']:
                    require((r['reply_hex'], r['steps'], r['stopped']) ==
                            (b['reply_hex'], b['steps'], b['stopped']), 'Changed continuation')
                else:
                    require(int(r['top']) in LABELS or int(b['top']) in LABELS,
                            'First token changed outside the specialist rows')
            answers.append(dict(group=name, category=question['category'], id=question['id'],
                                tag=tag, ok=int(r['right']), reply_hex=r['reply_hex']))
        if hidden and tag in HEADS:
            replay_error[tag] = replay(name, tag, runs['lean'], records, weights[tag])
        for cat in (('syllables', 'control') if name in ('exam', 'rep') else ('all',)):
            indices = {i for i, q in enumerate(data) if cat == 'all' or q['category'] == cat}
            require(indices, 'Empty evaluation slice')
            scores.append(statistics(name, cat, tag, runs, indices))
    if not raw:
        def match(file, calculated):
            reported = [r for r in read(RESULTS/file) if r['group'] == name]
            normalize = lambda r: tuple(sorted((k, str(v)) for k,v in r.items()))
            require(sorted(map(normalize, reported)) == sorted(map(normalize, calculated)),
                    f'{name} discrepancy in {file}')
        match('summary.csv', scores)
        match('answers.csv', answers)
    return dict(rows=scores, max_abs_logit_replay_error=replay_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('groups', nargs='*', default=['exam', 'seen', 'other', 'rep'])
    parser.add_argument('--source', type=Path, help='Original Gemma E2B GGUF')
    parser.add_argument('--hidden', action='store_true', help='Verify first-step logits from saved states')
    parser.add_argument('--raw', action='store_true', help='Skip comparison with published score tables')
    args = parser.parse_args()
    lock = RESULTS/'frozen.json'
    require(digest(lock.read_bytes()) == LOCK, 'Specialist snapshot changed')
    for file, sig in meta(lock).items():
        require(digest((ROOT/file).read_bytes()) == sig, f'Frozen input changed: {file}')
    if args.source:
        source_check(args.source)
    weights = {name: load_adapter(name, args.hidden) for name in HEADS}
    if args.hidden:
        for head in HEADS:
            tune_check(head, weights[head])
    base = meta(ROOT/'recipes/lean.json')['package']['bytes']
    require(base == 1411991831 and base + 3480 <= 3041378400//2, 'Package accounting')
    report = dict(frozen_sha256=LOCK, source_header_checked=bool(args.source), adapter_bytes=3480,
                  package_bytes=base+3480, hidden_replay=args.hidden, checked_tables=not args.raw)
    for name in args.groups:
        report[name] = audit(name, weights, args.hidden, args.raw)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
