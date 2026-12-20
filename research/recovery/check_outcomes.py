#!/usr/bin/env python3
"""Independent stdlib audit. Run from any directory, defaulting to development.
After candidate lock, run "python check_outcomes.py dev blind1 blind2".
--source Q4_0.gguf uses local work/*.np{y,z} to independently reconstruct
the initial ranking and all masks. --packages also reads the packed weights.
No model inference. Only aggregates are written to stdout.
"""
import argparse
from array import array
import ast
import base64
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys
import zipfile
import zlib


ROOT = Path(__file__).resolve().parent
CP, RES, WORK = ROOT.parent / 'compact', ROOT / 'results', ROOT / 'work'
N, ORIGINAL, PREVIOUS, CAP = 262144, 3041378400, 1489526519, 1520689200
K, OLD_K = 36512, 31389
FROZEN_SHA = '592d87761faa3314ff66e57ff3a40e2ad2b5a6ae3a52f84e6ffce732c79f3d85'
# Independent replay of NumPy 2.3.5 PCG64(555): permute each category's
# indices in alphabetical category order, take 10 of 40, then permute 40.
DEV_ORDER_SHA = '3bb902c7edbf4ad5d10c975195896f2a87fd298970e783e90e810904519072a3'
PUD_SHA = '8c23ea47522ca67cca7d1783e536aaa11e01a4b28465b9c40b7d222bf64863d2'
PUD_LENGTHS_SHA = (
    'd2a1e55a53a8701a7751a88ffebe1cf551755f14dcd81585c58390c3a722c0e7',
    '33cd63b0687133bdcdd6f260944d718e00defa4231db1bc539ce28163069f524',
)


def check(condition, why):
    if not condition:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_file(path, expected):
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    check(digest == expected, f'Hash mismatch: {path}')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t' if path.suffix == '.tsv' else ','))


def unpack(encoded):
    return zlib.decompress(base64.b64decode(encoded, validate=True))


def vector(kind, raw, size):
    out = array(kind)
    out.frombytes(raw)
    check(out.itemsize == size and len(out) == N, 'Wrong count array length')
    if sys.byteorder == 'big':
        out.byteswap()
    return out


def npvec(filename, key=None):
    """Read these v1 one-dimensional NumPy vectors without importing NumPy."""
    if key:
        with zipfile.ZipFile(WORK / filename) as z:
            b = z.read(key + '.npy')
    else:
        b = (WORK / filename).read_bytes()
    check(b[:8] == b'\x93NUMPY\x01\x00', 'Unexpected NPY format')
    offset = 10 + int.from_bytes(b[8:10], 'little')
    header = ast.literal_eval(b[10:offset].decode('ascii'))
    check(header['shape'] == (N,), 'Unexpected shape')
    return vector({'<i8': 'q', '<f8': 'd'}[header['descr']], b[offset:], 8)


def rebuild(source, old, kl):
    """Use original token metadata and training counts. No development labels."""
    with source.open('rb') as f:
        data = f.read(15819776)

    def metadata(key, dtype):
        start = data.index(key) + len(key)
        check(struct.unpack_from('<IIQ', data, start) == (9, dtype, N), 'GGUF metadata')
        return start + 16

    types = struct.unpack_from(f'<{N}i', data, metadata(b'tokenizer.ggml.token_type', 5))
    at = metadata(b'tokenizer.ggml.tokens', 8)
    wiki, ewt = npvec('train.npz', 'wiki'), npvec('train.npz', 'ewt')
    code = vector('I', unpack(load(CP / 'results/code.json')['counts_little_u32']), 4)
    lex, synth = npvec('eng.npz', 'peak'), npvec('synth.npy')
    fixed, prior, adjusted, frequency, pieces = set(), [], [], [], []
    early, script = set(), []
    norm = statistics.median(kl.values()) + .20
    for i in range(N):
        length, = struct.unpack_from('<Q', data, at)
        token = data[at + 8:at + 8 + length].decode().replace('▁', ' ')
        at += 8 + length
        pieces.append(bytes.fromhex(token[3:5]) if types[i] == 6 else token.encode())
        if i < 512 or types[i] != 1 or (len(token) == 1 and ord(token) <= 0x24f):
            fixed.add(i)
        count = math.sqrt(wiki[i] + 4*ewt[i]) + 2.5*math.sqrt(code[i]) + math.sqrt(3e6*lex[i])
        frequency.append(count)
        score = count + .9*(token.isascii() and len(token.strip()) <= 3) + 4*min(math.sqrt(synth[i]), 4)
        prior.append(score)
        if i in kl:
            score *= min(1.8, max(.7, ((kl[i] + .20)/norm)**.35))
        adjusted.append(score)
        fragment = token.strip()
        if len(fragment) == 1 and ord(fragment) < 0x2000:
            early.add(i)
        if not token.isascii():
            if len(fragment) <= 3:
                score += 10/(1 + i/20000)
            if len(fragment) == 1:
                score += 3.7
        script.append(score)
    by_freq = sorted((i for i in range(N) if i not in old), key=frequency.__getitem__, reverse=True)
    check(by_freq[:6144] == list(kl), 'Scanner order differs from count ranking')
    ranked = sorted(range(N), key=lambda i: (i not in fixed, -adjusted[i], i))
    unadjusted = sorted(range(N), key=lambda i: (i not in fixed, -prior[i], i))
    check(len(fixed) <= 18432, 'Incomplete forced set')
    protected = fixed | early
    check(len(protected) <= K, 'Script mask cannot fit protected rows')
    priority = sorted(range(N), key=lambda i: (i not in protected, -script[i], i))
    return {'lean': set(ranked[:18432]), 'adaptive': set(ranked[:K]),
            'prior': set(unadjusted[:K]), 'script': set(priority[:K])}, pieces


def scan(old):
    """Check necessary KL consistency conditions. Logit vectors are not in CSV."""
    kl = {}
    flips = 0
    for r in rows(RES / 'impact.csv'):
        i, a, b = (int(r[k]) for k in ('id', 'top0', 'top1'))
        check(all(0 <= y < N for y in (i, a, b)) and i not in old and i not in kl, 'Scanner IDs')
        d, s, p, q = (float(r[k]) for k in ('kl_nats', 'symmetric_kl_nats', 'teacher_prob', 'student_prob'))
        check(math.isfinite(d+s) and d >= 0 and 1/N <= p < 1 and 0 < q < 1, 'Scanner probabilities')
        check((q >= 1/N if a == b else q <= .500001), 'Student probability and winner disagree')
        # Aggregate all but the teacher winner. Data processing bounds both KL directions.
        log1, log0 = math.log(p/q), math.log((1-p)/(1-q))
        check(d + 1e-5 >= p*log1 + (1-p)*log0, 'Forward KL lower bound')
        check(2*s - d + 1e-5 >= -q*log1 - (1-q)*log0, 'Reverse KL lower bound')
        kl[i] = d
        flips += a != b
    check(len(kl) == 6144, 'Incomplete scan')
    return kl, flips


def layer_checks(kl):
    """Test full restoration and measure repeatability when batch size changes."""
    full = (1 << 35) - 1
    masks = {f'first{n}': (1 << n)-1 for n in (0, 4, 8, 12, 16, 24, 32, 35)}
    masks.update({f'last{n}': ((1 << n)-1) << (35-n) for n in (8, 16, 24)})
    masks['middle'] = ((1 << 16)-1) << 8
    probes = rows(RES / 'layers.csv')
    check(len(probes) == len(masks)*96, 'Partial layer probe')
    sample = rows(RES / 'impact.csv')[::64]
    control = [r for r in probes if r['group'] == 'first0']
    for group, mask in masks.items():
        records = [r for r in probes if r['group'] == group]
        check([r['id'] for r in records] == [r['id'] for r in sample], 'Layer selection')
        for row, ref in zip(records, control):
            check(int(row['mask']) == mask and float(row['kl_nats']) >= -1e-7 and
                  row['top0'] == ref['top0'] and row['teacher_prob'] == ref['teacher_prob'],
                  'Layer intervention or teacher mismatch')
            if mask == full:
                check(abs(float(row['kl_nats'])) < 1e-7 and row['top0'] == row['top1'],
                      'Full restoration failed')
    repeat = kl.copy()
    repeat.update({int(r['id']): float(r['kl_nats']) for r in control})
    def choose(scores):
        return set(sorted(scores, key=scores.get, reverse=True)[:K-OLD_K])
    shifts = [abs(float(x['kl_nats']) - float(y['kl_nats'])) for x, y in zip(sample, control)]
    return dict(rows=len(sample), kl_different=sum(s != 0 for s in shifts),
                kl_mean_abs=statistics.mean(shifts), kl_max_abs=max(shifts),
                teacher_flips=sum(x['top0'] != y['top0'] for x, y in zip(sample, control)),
                student_flips=sum(x['top1'] != y['top1'] for x, y in zip(sample, control)),
                selections_displaced=len(choose(kl)-choose(repeat)))


def verify_fit(recipe):
    """Verify choice from the validation table, without recomputing the ridge fit."""
    scores = rows(RES / (recipe['tag'] + '_validation.csv'))
    grid = {(float(r['ridge']), int(r['rank'])) for r in scores}
    check(len(scores) == len(grid) == 20, 'Incomplete validation grid')
    best = max(scores, key=lambda r: float(r['improvement']))
    forced = float(best['strength']) < .01
    if forced:
        best = max(scores, key=lambda r: float(r['full_improvement']))
    gain = 1. if forced else float(best['strength'])
    check(recipe['rank'] == int(best['rank']) and recipe['ridge'] == float(best['ridge'])
          and recipe['gain'] == struct.unpack('<f', struct.pack('<f', gain))[0]
          and recipe['forced_control'] == forced
          and recipe['validation_improvement'] == float(best['improvement']),
          'Adapter hyperparameters mismatch')


def masks(args):
    old_recipe = load(CP / 'recipes/pu_12_0.json')
    previous = load(CP / 'results/transport/pu_12_0.json')
    check(previous['e2c'] == PREVIOUS and previous['byte_verified'], 'Old package')
    if args.packages:
        verify_file(CP / 'work/pu_12_0.e2c', previous['sha256'])
    old = {i for i, d in enumerate(unpack(old_recipe['depth_base64'])) if d == 35}
    check(len(old) == OLD_K, 'Old row count')
    kl, flips = scan(old)
    count = K - OLD_K
    expect = {'freq': old.union(list(kl)[:count]),
              'impact': old.union(sorted(kl, key=kl.__getitem__, reverse=True)[:count])}
    pieces = None
    if args.source:
        other, pieces = rebuild(args.source, old, kl)
        expect.update(other)
    exact = {'old': old}
    sizes = {'old': PREVIOUS, 'orig': ORIGINAL}
    info = {'scan_rows': len(kl), 'scanner_top_flips': flips,
            'different_restorations_per_arm': len(expect['freq'] - expect['impact']),
            'recomputed_frequency_and_prior': bool(args.source), 'checked_package_hashes': args.packages}
    if (RES / 'layers.csv').exists():
        info['layer_probe'] = layer_checks(kl)
    # Other experiments can share recipes/. Only inspect the original frozen roster.
    paths = [ROOT / filename for filename in load(RES / 'frozen.json')['files']
             if filename.startswith('recipes/')]
    for path in sorted(paths):
        recipe = load(path)
        name = path.stem
        if name.endswith('_lora'):
            base = name[:-5]
            verify_fit(recipe)
            data = base64.b64decode(recipe['adapter_base64'], validate=True)
            magic, rank, gain = struct.unpack_from('<8sif', data)
            check(magic == b'PLORA001' and recipe['format'] == 'Q4_K' and recipe['tag'] == base and
                  1 <= rank == recipe['rank'] <= 128 and 0 < gain == recipe['gain'] <= 1 and
                  len(data) == recipe['bytes'] == 16 + rank*1728 and sha(data) == recipe['sha256'],
                  f'{name} adapter encoding')
            if args.packages:
                verify_file(WORK / f'{base}.lora', recipe['sha256'])
            sizes[name] = sizes[base] + len(data)
            exact[name] = exact[base]
            continue
        file, package = recipe['file'], recipe['package']
        depth = unpack(recipe['depth_base64'])
        check(len(depth) == N and set(depth) == {0, 35}, 'Unexpected depth values')
        mask = {i for i, d in enumerate(depth) if d == 35}
        n = len(mask)
        check(name == recipe['tag'] and file['ids'] == N and file['distinct_retained'] == n and
              file['blocks'] == N + 34*n and file['pca'], f'{name} layout')
        check(n == (18432 if name == 'lean' else K), f'{name} exact-row budget')
        if name in expect:
            check(mask == expect[name], f'{name} mask mismatch')
        delta = 34 * 176 * (n - OLD_K)
        check(file['bytes'] == previous['gguf'] + delta and package['bytes'] == PREVIOUS + delta,
              f'{name} byte accounting')
        if args.packages:
            verify_file(WORK / (name + '.e2c'), package['sha256'])
        exact[name], sizes[name] = mask, package['bytes']
    check({'freq', 'impact'} <= exact.keys(), 'Matched controls absent')
    check('lean' not in exact or 'adaptive' not in exact or exact['lean'] <= exact['adaptive'], 'Nested masks')
    check(all(sizes[k] <= CAP for k in exact), 'Oversized package including adapter')
    info['masks_reconstructed'] = sorted(expect.keys() & exact.keys())
    info['packages'] = {k: dict(bytes=sizes[k], exact_rows=len(v), restored=len(v-old),
                                demoted=len(old-v)) for k, v in exact.items()}
    return exact, sizes, info, pieces


def panel(name):
    pud = []
    if name == 'dev':
        samples = {r['id']: r for r in rows(ROOT / 'synthetic/dev.tsv')}
        selected = load(RES / 'dev/selected.json')
        check(len(selected) == len(set(selected)) == 40, 'Development selection')
        check(sha(('\n'.join(selected)+'\n').encode()) == DEV_ORDER_SHA, 'Development order')
        texts = [samples[i] for i in selected]
        prompts = rows(CP / 'confirm/chat.tsv')
    else:
        folder = ROOT / name
        for line in (folder / 'SHA256SUMS').read_text().splitlines():
            digest, fname = line.split()
            verify_file(folder / fname, digest)
        texts = rows(folder / 'texts.tsv')
        prompts = rows(folder / 'prompts.tsv')
        key = {r['id']: r['gold'] for r in rows(folder / 'gold.tsv')}
        check(len(key) == len(prompts) == 32, 'Blind prompt count')
        for r in prompts:
            r['gold'] = key[r['id']]
        offset = int(name[-1])-1
        lengths = load(RES / 'pud_lengths.json')[name]
        sig = sha(','.join(map(str, lengths)).encode())
        check(len(lengths) == 40 and sig == PUD_LENGTHS_SHA[offset], 'PUD byte lengths')
        treebank = CP / 'corpus/test.conllu'
        if treebank.is_file():
            verify_file(treebank, PUD_SHA)
            items = [line[9:].strip() for line in treebank.read_text(encoding='utf-8').splitlines()
                     if line.startswith('# text = ')]
            pud = items[offset::25]
            check(len(items) == 1000 and [len(s.encode()) for s in pud] == lengths, 'PUD order')
    cats = ('general', 'code', 'math', 'names')
    for items, counts in ((texts, (10, 12)), (prompts, (6, 8))):
        check(Counter(r['category'] for r in items) == dict.fromkeys(cats, counts[name != 'dev']),
              'Unbalanced authored examples')
    docs = [(r['category'], len(r['text'].encode())) for r in texts]
    if name != 'dev':
        docs.extend(('pud', size) for size in lengths)
    path = WORK / f'{name}.in'
    if path.is_file():
        lines = path.read_text(encoding='utf-8').splitlines()
        check(len(lines) == len(docs) + len(prompts), 'Input line count')
        check(lines[:len(texts)] == ['T\t' + r['text'] for r in texts], 'Text serialization')
        if pud:
            check(lines[len(texts):len(docs)] == ['T\t'+s for s in pud], 'PUD serialization')
        check(lines[len(docs):] == ['Q\t' + r['prompt'] for r in prompts], 'Prompt serialization')
    for q in prompts:
        q['group'] = name
    return docs, prompts, [r['text'].encode() for r in texts] + [x.encode() for x in pud]


def read_run(directory, tag, docs, prompts):
    def raw(name):
        return rows(directory / (tag + '.' + name + '.csv'))

    timing, = raw('time')
    events = raw('loss')
    chats = raw('chat')
    check((int(timing['docs']), int(timing['tokens']), int(timing['chats'])) ==
          (len(docs), len(events), len(prompts)), f'{tag} timing counts')
    check(len(chats) == len(prompts) and int(timing['peak_kib']) > 0, f'{tag} incomplete run')
    signature, tops, nll = [], [], []
    last_doc, pos, prev = -1, 0, 2
    for record in events:
        d, j, x, y, top = (int(record[k]) for k in ('doc', 'pos', 'input', 'target', 'top'))
        val = float(record['nll'])
        if d == last_doc + 1:
            last_doc, pos, prev = d, 0, 2
        check(0 <= d == last_doc < len(docs) and j == pos < 256 and x == prev, f'{tag} prefix')
        check(0 <= y < N and 0 <= top < N and math.isfinite(val) and val >= 0, f'{tag} token or NLL')
        check(val >= math.log(2)-1e-8 if top != y else val <= math.log(N)+1e-8, f'{tag} argmax')
        signature.append((d, j, x, y))
        tops.append(top)
        nll.append(val)
        pos, prev = j+1, y
    check(last_doc == len(docs)-1, f'{tag} missing docs')
    answers, lengths = [], []
    for i, (r, question) in enumerate(zip(chats, prompts)):
        n, g, stop = (int(r[k]) for k in ('prompt_tokens', 'generated', 'stopped'))
        check(int(r['doc']) == i and 0 < n <= 256 and 0 <= g <= 16 and stop == int(g < 16),
              f'{tag} response order or stopping')
        check(all(0 <= float(r[k]) < float('inf') for k in ('first_ms', 'decode_ms')), 'Chat timing')
        reply = bytes.fromhex(r['reply_hex']).decode('utf-8', errors='replace').strip()
        ok = bool(stop) and reply == question['gold']
        answers.append((ok, stop, reply))
        lengths.append(n)
    return dict(signature=signature, lengths=lengths, tops=tops, loss=nll, answers=answers,
                first_ms=[float(r['first_ms']) for r in chats], peak_kib=int(timing['peak_kib']))


def compare(tag, now, base, docs, mask, size):
    check(now['signature'] == base['signature'] and now['lengths'] == base['lengths'],
          f'{tag} unmatched evaluation tokens')
    ok = {i for i, r in enumerate(now['answers']) if r[0]}
    ref = {i for i, r in enumerate(base['answers']) if r[0]}
    cats = sorted({k for k, _ in docs})
    groups = {}
    for group in cats + ['pooled']:
        selected = {i for i, (k, _) in enumerate(docs) if group == 'pooled' or group == k}
        nbytes = sum(docs[d][1] for d in selected)
        indices = [i for i, (d, *_) in enumerate(base['signature']) if d in selected]
        def total(rec):
            return math.fsum(rec['loss'][i] for i in indices)
        bpb = total(now)/(math.log(2)*nbytes)
        pct = 100*(total(now)/total(base) - 1)
        groups[group] = dict(docs=len(selected), positions=len(indices), bpb=bpb, delta_pct=pct,
                             loss_pass=int(pct <= (1 if group == 'pooled' else 2)))
    all_scores = groups.pop('pooled')
    before = 0
    affected = set()
    seen = False
    for i, (d, j, x, _) in enumerate(now['signature']):
        seen = (seen and j != 0) or (mask is not None and x not in mask)
        if seen:
            affected.add(d)
        elif now['tops'][i] != base['tops'][i]:
            before += 1
    changed = sum(x[1:] != y[1:] for x, y in zip(now['answers'], base['answers']))
    worst = max(g['delta_pct'] for g in groups.values())
    result = dict(tag=tag, bytes=size, saved_pct=(1-size/ORIGINAL)*100, bpb=all_scores['bpb'],
                  delta_pct=all_scores['delta_pct'], worst_pct=worst,
                  top_changed=sum(a != b for a, b in zip(now['tops'], base['tops'])),
                  positions=len(now['signature']), correct=len(ok), prompts=len(now['answers']),
                  lost=len(ref-ok), gained=len(ok-ref), replies_changed=changed,
                  first_ms=statistics.median(now['first_ms']), peak_kib=now['peak_kib'],
                  passes=int(size <= CAP and not (ref-ok) and worst <= 2 and all_scores['loss_pass']))
    groups['all'] = all_scores
    return result, groups, dict(docs_exposed_to_coded_input=len(affected), flips_before_coded_input=before)


def reconcile(directory, tag, run, prompts, summary, details):
    """Compare only after computing scores. Bootstrap intervals are outside this audit."""
    def equal(derived, reported):
        for field, x in derived.items():
            if isinstance(x, str):
                good = x == reported[field]
            elif isinstance(x, int):
                good = x == int(reported[field])
            else:
                eps = {'first_ms': .005001, 'bpb': 5.001e-8}.get(field, 5.001e-6)
                good = abs(x - float(reported[field])) <= eps
            check(good, f'{directory.name}/{tag}: {field} differs from published table')

    def mine(name):
        return [x for x in rows(directory / (name + '.csv')) if x['tag'] == tag]

    record, = mine('summary')
    equal(summary, record)
    records = mine('details')
    check(len(records) == len(details) and {r['category'] for r in records} == set(details), 'Group count')
    for record in records:
        equal(details[record['category']], record)
    records = mine('answers')
    check(len(records) == len(prompts), 'Answer count')
    for r, q, (ok, stop, reply) in zip(records, prompts, run['answers']):
        equal(dict(group=q['group'], id=q['id'], category=q['category'], stopped=stop,
                   correct=int(ok), reply_hex=reply.encode().hex()), r)


def audit(names, exact, sizes, pieces, partial):
    docs, prompts, runs = [], [], {}
    directory = RES / ('pooled' if len(names) > 1 else names[0])
    for name in names:
        folder = RES / name
        d, q, t = panel(name)
        tagsets = [{p.name[:-len(ext)] for p in folder.glob('*' + ext) if p.stat().st_size}
                   for ext in ('.time.csv', '.loss.csv', '.chat.csv')]
        tags = set.intersection(*tagsets)
        check('orig' in tags, 'Missing completed reference')
        check(not runs or runs.keys() == tags, 'Mismatched panels')
        if not partial:
            check(all(group == tags for group in tagsets), 'Partial CSV run')
        for tag in sorted(tags):
            rec = read_run(folder, tag, d, q)
            if pieces and tag == 'orig':
                decoded = [bytearray() for _ in d]
                for i, _, _, y in rec['signature']:
                    decoded[i].extend(pieces[y])
                check(decoded[:len(t)] == t, 'Source-token round trip')
                check(list(map(len, decoded)) == [x[1] for x in d], 'Token byte lengths')
            if tag not in runs:
                runs[tag] = rec
            else:
                rec['signature'] = [(i+len(docs), j, x, y) for i,j,x,y in rec['signature']]
                for k in rec:
                    if k == 'peak_kib':
                        runs[tag][k] = max(runs[tag][k], rec[k])
                    else:
                        runs[tag][k].extend(rec[k])
        docs.extend(d)
        prompts.extend(q)
    if not partial:
        check(runs.keys() == sizes.keys(), 'Missing frozen model or unexpected tag')
        reported = [r['tag'] for r in rows(directory / 'summary.csv')]
        check(len(reported) == len(runs) and set(reported) == runs.keys(), 'Incomplete summary')
    scores = {}
    for tag, run in runs.items():
        summary, details, extra = compare(tag, run, runs['orig'], docs, exact.get(tag), sizes[tag])
        if not partial:
            reconcile(directory, tag, run, prompts, summary, details)
        scores[tag] = dict(**summary, **extra, groups=details)
    return scores


def verify_lock(tags):
    path = RES / 'frozen.json'
    check(sha(path.read_bytes()) == FROZEN_SHA, 'Frozen snapshot changed')
    cfg = load(path)
    for filename, digest in cfg['files'].items():
        verify_file(ROOT / filename, digest)
    check(set(cfg['tags']) == tags, 'Package inventory differs from lock')
    candidates = rows(RES / 'dev/summary.csv')
    best = min((r for r in candidates if r['tag'] != 'orig'),
               key=lambda r: (int(r['lost']), -int(r['passes']), float(r['worst_pct']),
                              float(r['delta_pct'])))
    check(best['tag'] == cfg['primary'] == 'script', 'Primary selection')
    return dict(sha256=FROZEN_SHA, files=len(cfg['files']), primary=cfg['primary'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panels', nargs='*', default=['dev'], help='dev, blind1, blind2')
    parser.add_argument('--source', type=Path, help='Q4_0.gguf with training arrays under work/')
    parser.add_argument('--packages', action='store_true', help='Also verify on-disk E2C and adapter hashes')
    parser.add_argument('--partial', action='store_true', help='Completed runs only, skip published tables')
    args = parser.parse_args()
    check(set(args.panels) <= {'dev', 'blind1', 'blind2'}, 'Unknown panel')
    verify_file(RES / 'frozen.json', FROZEN_SHA)
    exact, sizes, report, pieces = masks(args)
    report['frozen'] = verify_lock(sizes.keys())
    report['compared_tables_excluding_bootstrap'] = not args.partial
    for panel_name in args.panels:
        report[panel_name] = audit([panel_name], exact, sizes, pieces, args.partial)
    if 'blind1' in report and 'blind2' in report and not args.partial:
        report['pooled'] = audit(['blind1', 'blind2'], exact, sizes, pieces, False)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
