#!/usr/bin/env python3
"""Emit number of allowed letters and prompt only, in frozen task order."""
import argparse
from collections import Counter
from pathlib import Path
import sys

DEFAULT = Path(__file__).resolve().parent/'tasks'/'test.tsv'
TYPES = {'piqa':2, 'mmlu_redux':4, 'arc_challenge':4, 'boolq':2}


def blinded(path, per_task=None):
    lines = path.read_text(encoding='utf-8').splitlines()
    if not lines or lines[0] != 'task\tid\tprompt\tgold':
        raise ValueError('Expected the frozen benchmark schema')
    counts, ids = Counter(), set()
    out = []
    for line in lines[1:]:
        # Choice counts come from task definitions. No gold labels enter inference.
        task, uid, prompt = line.rsplit('\t',1)[0].split('\t')
        k = TYPES[task]
        if uid in ids or not uid or not prompt or prompt != prompt.strip():
            raise ValueError('Duplicate ID or invalid prompt')
        if any(' '+c+') ' not in prompt for c in 'ABCD'[:k]):
            raise ValueError('Choice marker missing')
        counts[task] += 1
        ids.add(uid)
        if per_task is None or counts[task] <= per_task:
            out.append(f'{k}\t{prompt}\n')
    if not out or (per_task is not None and any(n < per_task for n in counts.values())):
        raise ValueError('Insufficient examples')
    return ''.join(out).encode('utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT)
    parser.add_argument('--per-task', '--n', type=int, help='First N questions of each task')
    args = parser.parse_args()
    sys.stdout.buffer.write(blinded(args.input, args.per_task))
