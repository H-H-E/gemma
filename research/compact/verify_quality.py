"""Independent post-run audit of one full-vocabulary block model against base.

Run after score.py. Example: python verify_quality.py pu_12_0 [--confirm].
Standard library only. No model, runner or project scorer is loaded.
"""
import argparse
import base64
import csv
import hashlib
import json
import math
from pathlib import Path
import zlib

HERE = Path(__file__).resolve().parent
VOCAB, BOS = 262144, 2  # original GGUF tokenizer.ggml.bos_token_id
PUD_HASH = '8c23ea47522ca67cca7d1783e536aaa11e01a4b28465b9c40b7d222bf64863d2'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, tag=None):
    with path.open('r', encoding='utf-8', newline='') as fp:
        sep = '\t' if path.suffix == '.tsv' else ','
        return [r for r in csv.DictReader(fp, delimiter=sep, strict=True)
                if tag is None or r['tag'] == tag]


def sources(data, offset):
    texts, prompts = read(data/'texts.tsv'), read(data/'chat.tsv')
    require(len(texts) == 48 and len(prompts) == 24, 'source suite size')
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (data/'texts.tsv', data/'chat.tsv')}
    if (data/'SHA256SUMS').exists():
        for line in (data/'SHA256SUMS').read_text().splitlines():
            if line.strip():
                digest, name = line.split(maxsplit=1)
                name = Path(name.lstrip('*')).name
                if name in hashes:
                    require(hashes[name] == digest, 'frozen file changed '+name)
    # Parse CoNLL-U records as UTF-8 bytes. Only materialize this suite's subset.
    corpus = (HERE/'corpus/test.conllu').read_bytes()
    hashes['test.conllu'] = hashlib.sha256(corpus).hexdigest()
    require(hashes['test.conllu'] == PUD_HASH, 'unexpected PUD corpus')
    records = corpus.rstrip().split(b'\n\n')
    require(len(records) == 1000, 'PUD record count')
    for j in range(offset, 1000, 25):
        line, = [x for x in records[j].splitlines() if x.startswith(b'# text = ')]
        texts.append(dict(id='pud'+str(j), category='pud',
                          text=line.partition(b'= ')[2].decode('utf-8').strip()))
    require(len({r['id'] for r in texts}) == 88 and len({r['id'] for r in prompts}) == 24,
            'duplicate ids')
    return texts, prompts, hashes


def positions(path):
    docs = [[] for _ in range(88)]
    for row in read(path):
        i, j, target, top = (int(row[k]) for k in ('doc', 'pos', 'id', 'top'))
        nll = float(row['nll'])
        require(0 <= i < 88 and j == len(docs[i]) < 256, 'invalid loss index')
        require(0 <= top < VOCAB and 0 <= target < VOCAB, 'invalid token id')
        require(math.isfinite(nll) and nll >= 0, 'invalid NLL')
        docs[i].append((target, top, nll))
    require(all(docs), 'missing documents')
    return docs


def questions(path, prompts):
    rows = read(path)
    require(len(rows) == len(prompts), 'chat count')
    result = []
    for i, (row, question) in enumerate(zip(rows, prompts)):
        stopped, length = int(row['finished']), int(row['outputs'])
        require(int(row['doc']) == i and 0 <= length <= 16 and stopped == int(length < 16),
                'chat completion status')
        reply = bytes.fromhex(row['hex'])
        text = reply.decode('utf-8', 'replace')
        ok = bool(stopped) and text.strip() == question['gold']
        result.append((reply, int(row['prompt']), stopped, ok))
    return result


def exposure(ref, trial, cfg):
    packed = base64.b64decode(cfg['depth_base64'], validate=True)
    depth = zlib.decompress(packed)
    require(len(depth) == VOCAB and max(depth) == depth[BOS] == 35, 'depth recipe or BOS')
    require(depth.count(35) == cfg['file']['distinct_retained'], 'incorrect retained count')
    before, after = [], []
    docs_nonexact = targets = 0
    for a, b in zip(ref, trial, strict=True):
        exposed = False
        for (y, top, nll), (y2, top2, nll2) in zip(a, b, strict=True):
            require(y == y2, 'different target sequences')
            (after if exposed else before).append((top != top2, abs(nll-nll2)))
            # Current target enters the context only on the next prediction.
            if depth[y] < 35:
                exposed = True
                targets += 1
        docs_nonexact += int(exposed)
    require(not any(changed or error for changed, error in before),
            'NLL or argmax changed before a nonexact input')
    return dict(docs_with_nonexact_targets=docs_nonexact, nonexact_targets=targets,
                positions=len(before)+len(after), unexposed=len(before), exposed=len(after),
                top_changes_before=sum(x for x, _ in before),
                top_changes_after=sum(x for x, _ in after),
                max_abs_nll_drift_before=max(e for _, e in before))


def compare(row, **expected):
    # Match published CSV precision, allowing only rounding at the final digit.
    for key, val in expected.items():
        if isinstance(val, tuple):
            x, digits = val
            ok = abs(x-float(row[key])) <= 0.5001*10**(-digits)
        else:
            ok = str(val) == row[key]
        require(ok, f'{row.get("tag","")} {key}: observed {val}, reported {row[key]}')


def verify(tag, confirm):
    root = HERE/'results'
    if confirm:
        root = root/'confirm'
    data = HERE/('confirm' if confirm else 'hold')
    docs, prompts, hashes = sources(data, 5 if confirm else 12)
    sizes = [len(r['text'].encode('utf-8')) for r in docs]
    for i, row in enumerate(read(root/'lengths.csv')):
        compare(row, id=docs[i]['id'], category=docs[i]['category'], bytes=sizes[i])
    require(len(read(root/'lengths.csv')) == len(docs), 'length list mismatch')
    cfg = json.loads((HERE/'recipes'/(tag+'.json')).read_text())
    require(cfg['tag'] == tag and cfg['file']['ids'] == VOCAB, 'wrong full-vocabulary model')
    ref = positions(root/'base.loss.csv')
    trial = positions(root/(tag+'.loss.csv'))
    trace = exposure(ref, trial, cfg)
    initial = questions(root/'base.chat.csv', prompts)
    proposed = questions(root/(tag+'.chat.csv'), prompts)
    require(all(a[1] == b[1] for a, b in zip(initial, proposed)), 'chat prompt lengths')
    categories = sorted({d['category'] for d in docs}) + ['all']
    require(len(categories) == 6, 'unexpected group count')
    result = dict(tag=tag, suite=data.name, source_sha256=hashes, exposure=trace, groups={})
    for name, predictions, answers in [('base', ref, initial), (tag, trial, proposed)]:
        lost = sum(a[3] and not b[3] for a, b in zip(initial, answers))
        gained = sum(not a[3] and b[3] for a, b in zip(initial, answers))
        changed = sum(a[0] != b[0] for a, b in zip(initial, answers))
        correct = sum(a[3] for a in answers)
        finished = sum(a[2] for a in answers)
        passed = lost == 0
        records = read(root/'scores.csv', name)
        require(sorted(r['group'] for r in records) == sorted(categories), 'group coverage')
        for group in categories:
            ids = [i for i, d in enumerate(docs) if group == 'all' or d['category'] == group]
            size = sum(sizes[i] for i in ids)
            total = sum(len(ref[i]) for i in ids)
            original = math.fsum(x[2] for i in ids for x in ref[i])
            measured = math.fsum(x[2] for i in ids for x in predictions[i])
            bpb = measured / (size*math.log(2))
            relative = (measured-original)/original
            top = sum(a[1] != b[1] for i in ids for a, b in zip(ref[i], predictions[i]))
            good = relative <= (0.01 if group == 'all' else 0.02)
            passed &= good
            row, = [r for r in records if r['group'] == group]
            compare(row, docs=len(ids), same_docs=len(ids), bytes=size, original=total,
                    tokens=total, common_positions=total, changed_top=top, bpb=(bpb, 7),
                    delta=(relative, 7), pass_loss=int(good))
            if name == tag:
                result['groups'][group] = dict(documents=len(ids), bytes=size, positions=total,
                     baseline_bpb=original/(size*math.log(2)), candidate_bpb=bpb,
                     relative_change=relative, changed_top=top, pass_loss=good)
        summary, = read(root/'summary.csv', name)
        compare(summary, ids=VOCAB, same_docs=len(docs), tokens=total, correct=correct,
                finished=finished, lost=lost, gained=gained, changed=changed, bpb=(bpb, 6),
                delta=(relative, 7), pass_screen=int(passed))
        if name == tag:
            result['chat'] = dict(prompts=len(prompts), baseline_correct=sum(a[3] for a in initial),
                 candidate_correct=correct, candidate_finished=finished, lost=lost, gained=gained,
                 changed=changed)
            result['pass_screen'] = passed
    result['verified'] = True
    result['scope'] = 'Recomputed from logged NLL and replies. No new inference or full logit comparison.'
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag', nargs='?', default='pu_12_0')
    cli.add_argument('--confirm', action='store_true')
    args = cli.parse_args()
    print(json.dumps(verify(args.tag, args.confirm), indent=2, allow_nan=False))
