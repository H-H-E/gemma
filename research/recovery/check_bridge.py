#!/usr/bin/env python3
"""Standalone follow-up audit, separate from the two-panel experiment.

--source Q4_0.gguf reconstructs the ranking from local work arrays.
--setup-only checks the panel, mask and sizes before scores exist.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import unicodedata
from unittest.mock import patch

import check_outcomes as c


def selected(source, lean, script):
    old = c.load(c.CP/'recipes/pu_12_0.json')
    keep = {i for i, d in enumerate(c.unpack(old['depth_base64'])) if d == 35}
    kl, _ = c.scan(keep)
    expected, pieces = c.rebuild(source, keep, kl)
    c.check(lean == expected['lean'] and script == expected['script'], 'Parent masks')
    wiki, ewt = c.npvec('train.npz','wiki'), c.npvec('train.npz','ewt')
    code = c.vector('I', c.unpack(c.load(c.CP/'results/code.json')['counts_little_u32']), 4)
    synth, lex = c.npvec('synth.npy'), c.npvec('eng.npz','peak')
    norm = .2 + statistics.median(kl.values())

    def order(i):
        w = pieces[i].decode().strip()
        risk = math.sqrt(wiki[i]+4*ewt[i]) + 2.5*math.sqrt(code[i]) + math.sqrt(3e6*lex[i])
        risk += 4*min(4, math.sqrt(synth[i]))
        if i in kl:
            risk *= min(1.8, max(.7, ((kl[i]+.2)/norm)**.35))
        bonus = 9/(1+i/20000) if len(w) <= 3 and not w.isascii() else 0
        bonus += 4.4*(len(w) == 1 and not w.isascii())
        bonus += 3*any(unicodedata.category(x).startswith('M') for x in w)
        return -(risk+bonus), i
    return lean.union(sorted(script-lean, key=order)[:3552])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--setup-only', action='store_true')
    args = parser.parse_args()
    lock = c.RES/'bridge_lock.json'
    c.verify_file(lock, '1cbce95e2d972aced36d46dee00abf41d3051d0397e0897d18dc451a4409240a')
    for name, sig in c.load(lock).items():
        c.verify_file(c.ROOT/name, sig)
    c.verify_file(c.RES/'frozen.json', c.FROZEN_SHA)
    c.verify_file(c.ROOT/'recipes/script.json', c.load(c.RES/'frozen.json')['files']['recipes/script.json'])
    masks, sizes = {}, {'orig': c.ORIGINAL}
    for tag, n in [('lean', 18432), ('script', 36512), ('bridge', 21984)]:
        r = c.load(c.ROOT/'recipes'/f'{tag}.json')
        depth = c.unpack(r['depth_base64'])
        masks[tag] = {i for i, x in enumerate(depth) if x == 35}
        sizes[tag] = r['package']['bytes']
        c.check(len(depth) == c.N and set(depth) == {0,35} and r['file']['pca'] and
                len(masks[tag]) == n == r['file']['distinct_retained'] and
                r['file']['blocks'] == c.N+34*n and sizes[tag] == c.PREVIOUS+34*176*(n-c.OLD_K),
                'Layout or package size')
        path = c.WORK/f'{tag}.e2c'
        if path.exists():
            c.check(path.stat().st_size == sizes[tag], 'Package length on disk')
    lean, script, bridge = (masks[k] for k in ('lean','script','bridge'))
    c.check(lean < bridge <= lean|script, 'Added rows')
    if args.source:
        c.check(selected(args.source, lean, script) == bridge, 'Bridge risk order')
    control = c.load(c.RES/'control.json')
    c.check(control['verified'] and control['decoded_bytes'] == c.ORIGINAL, 'Same-codec control')
    cap = control['bytes']//2
    margin = cap - sizes['bridge']
    c.check(margin >= 3480, 'Insufficient room for a specialist')
    report = dict(control_bytes=control['bytes'], cap=cap, bridge_bytes=sizes['bridge'],
                  saved_pct=100*(1-sizes['bridge']/control['bytes']), headroom=margin,
                  with_one_specialist_headroom=margin-3480, row_ranking_verified=bool(args.source))
    # Reuse the input and score checks with a locally scoped third PUD digest.
    # The original script and its pinned pair remain unchanged.
    sig = '5ecfbfa1a319c66e3cb6209073f7b33b8920c37484a5059e63813a9dc9f5b398'
    with patch.object(c, 'PUD_LENGTHS_SHA', c.PUD_LENGTHS_SHA+(sig,)):
        c.panel('blind3')
        if not args.setup_only:
            sizes.pop('script')
            report['vs_original_gguf'] = c.audit(['blind3'], masks, sizes, None, False)
            for tag, row in report['vs_original_gguf'].items():
                row['same_codec_pass'] = bool(row['passes'] and sizes[tag] <= cap)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
