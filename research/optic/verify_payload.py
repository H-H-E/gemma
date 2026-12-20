"""Independent, stdlib-only OPLE0001/OPLE0002 audit. From research/optic run
BASE=/path/to/stack python -B verify_payload.py after rebuilding the seven arms.

Reads the pinned GGUF, the E2C body, the fitted dictionary and the binary
sidecars. No packer, inference code, task labels or predictions are imported.
"""
import base64
import csv
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
import zlib

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'work'
REF = ROOT.parent / 'recovery'
SRC = Path(os.environ.get('BASE', ROOT.parent / 'compact/work/base')) / 'Q4_0.gguf'
SOURCE_SHA = '31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132'
BODY_SHA = '007f80427d78b91a6bf8b306324e14dd070ab821c3e15037ce94649d06c369d6'
ORIG = 2866684087
N, L, D, G, C, Q = 262144, 35, 256, 140, 4, 176
FULL = (1 << L) - 1
SPECIAL = {0, 1, 2, 3, 4, 46, 47, 48, 49, 50, 51, 52, 98, 100, 101, 105, 106,
           255999, 256000, 258880, 258881, 258882, 258883, 258884}
TAGS = ('optic', 'frequency', 'restore', 'spread', 'small', 'micro', 'tiered')
HIGH, COMMON, EXTRA = 110411, 136, 34
TIER_G = COMMON + EXTRA
# Independently read the measured fit caches cycle2.npz (muq, bq, cbq,
# codes in C order, no NPY headers) and tier/high.npy. Pin their digests
# so the audit is equally runnable without those optimizer intermediates.
FITTED = {
    G: ('36cb82f20bab8de2bef0629ca4131decf107c71573b0b435b65251863d09b870',
        'c63c797671ce374215e29c52eb82e0a222b28cb17ed802266be9e770670f1e6d',
        '8963d706c9b0a9bc49a05d45c0d431d0d5766c39843e787792976cb4e3a610e1',
        'd2fc8a4081e1dce21f298b9ac3b214310b9aafbf21df416c8a4c94cde794faf0'),
    TIER_G: ('64df6abcbed68959101c873f09ba76ec5bf925fa4ea636c491722a00cbe44d2c',
             'dfce18633cf3fbb667a52330aa4cf203b971df76e112c571e57c7ab44886c70d',
             'd6424afd65d2a0f0f9688b2f0f46adb92c5cf7d8ba425e9ef2bfb1e95faf3b08',
             '431f651f1760c9d0d1ce48640a66082a3f57f65198bda6cff0c21c7b3dc139e2')
}
HIGH_SHA = '1bf68d11eeda8a90cca4ec4ea347f2dbce6b1015442a6dc2db912fed1a7f6377'
HDR = struct.Struct('<8s6I')
ENTRY = struct.Struct('<IQ')
PARTS = {'mean_q5k': L*Q, 'decoder_q5k': G*C*L*Q, 'codebooks_q5k': G*C*Q,
         'address_u8': N*G}
TIER_PARTS = {'mean_q5k': L*Q, 'decoder_q5k': TIER_G*C*L*Q, 'codebooks_q5k': TIER_G*C*Q,
              'prefix_u8': N*COMMON, 'high_ids_u32': HIGH*4, 'suffix_u8': HIGH*EXTRA}
FIXED = HDR.size + sum(PARTS.values())
TIER_BYTES = HDR.size + sum(TIER_PARTS.values()) + len(SPECIAL)*(ENTRY.size + Q*L)


def need(ok, name):
    if not ok:
        raise ValueError(name)


def readj(path):
    return json.loads(path.read_bytes())


def inflate(value, n):
    stream = zlib.decompressobj()
    data = stream.decompress(base64.b64decode(value, validate=True), n+1)
    need(len(data) == n and stream.eof and not stream.unused_data, 'mask encoding')
    return data


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ple(image, offset, entries, expected):
    """Parse GGUF v3 types, skip variable-length strings, locate real tensor data."""
    i = offset

    def get(fmt):
        nonlocal i
        values = struct.unpack_from('<'+fmt, image, i)
        i += struct.calcsize('<'+fmt)
        return values

    def string():
        nonlocal i
        n, = get('Q')
        i += n
        return image[i-n:i]

    need(get('4sIQQ') == (b'GGUF', 3, 601, entries), 'GGUF header')
    widths = [1, 1, 2, 2, 4, 4, 4, 1, None, None, 8, 8, 8]
    directory = False
    for _ in range(entries):
        name = string()
        typ, = get('I')
        t, n = get('IQ') if typ == 9 else (typ, 1)
        if name == b'gemma4.ple_prefix.v1':
            need((typ, t, n) == (9, 0, 8*N), 'body directory size')
            need(image[i:i+n] == struct.pack('<II', 0, L) + struct.pack('<II', L, 0)*(N-1),
                 'body token-0 directory')
            directory = True
        if t == 8:
            for _ in range(n):
                size, = get('Q')
                i += size
        else:
            i += widths[t]*n
    need(directory == bool(offset), 'body directory presence')
    found = []
    for _ in range(601):
        name = string()
        rank, = get('I')
        shape = get('Q'*rank)
        typ, rel = get('IQ')
        if name == b'per_layer_token_embd.weight':
            need((shape, typ) == (expected, 13), 'PLE Q5_K shape')
            found.append(rel)
    need(len(found) == 1, 'unique PLE tensor')
    return (i+31)//32*32 + found[0]


def body_checks(src, start):
    p = WORK / 'body.e2c'
    info = readj(ROOT / 'results/body.json')
    with p.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as b:
        need(digest(b) == BODY_SHA == info['sha256'] and info['byte_verified'], 'body digest')
        need(len(b) == info['e2c'] == 1253980567, 'body length')
        need(info['verification']['source_sha256'] == SOURCE_SHA, 'body source')
        magic, raw, begin, end, count = struct.unpack_from('<8s4Q', b)
        need((magic, raw, count) == (b'E2BCPU01', 1428674880, 816), 'body framing')
        page = 4096
        pos = ple(b, page, 57, (D, L+1))
        need(pos == begin+2*page and pos+(L+1)*Q == end+page, 'body PLE position')
        need(b[pos:pos+L*Q] == src[start:start+L*Q] and b[pos+L*Q:end+page] == bytes(Q),
             'raw body sentinel and pad')
        cursor, total = end+page, end
        for _ in range(count):
            t, n, r = struct.unpack_from('<3I', b, cursor)
            need(t in (0, 2, 12, 255) and 0 < n <= 4194288 and 0 < r <= n+25, 'frame bounds')
            cursor += 12+r
            total += n
        need(cursor == len(b) and total == raw, 'body frame coverage')
        return dict(sha256=BODY_SHA, bytes=len(b), framed_bytes=raw, frames=count,
                    exact_token0=True, directory_checked=N)


def check_dictionary(data, groups):
    parts = PARTS if groups == G else TIER_PARTS
    need(len(data) == sum(parts.values()), 'dictionary length')
    i, offsets, hashes = 0, {}, {}
    for part, n in parts.items():
        offsets[part] = i
        hashes[part] = digest(data[i:i+n])
        if part.endswith('_q5k'):
            for a, b in struct.iter_unpack('<ee172x', data[i:i+n]):
                need(math.isfinite(a) and math.isfinite(b), part+' nonfinite Q5_K scale')
        i += n
    audit = dict(sha256=digest(data), components=parts, bytes=i, scales_finite=True,
                 component_sha256=hashes, address_rows_checked=N, groups=groups)
    if groups == G:
        addresses_sha = hashes['address_u8']
    else:
        # Reassemble the original 170-address rows, including implied zero
        # *addresses* (which can retrieve nonzero code vectors).
        high, last = bytearray(N), -1
        ranks = []
        for tid, in struct.iter_unpack('<I', data[offsets['high_ids_u32']:offsets['suffix_u8']]):
            need(last < tid < N and tid not in SPECIAL, 'tier index order or control row')
            high[tid] = 1
            ranks.append(tid)
            last = tid
        need(len(ranks) == HIGH and digest(high) == HIGH_SHA, 'high IDs vs measured fit')
        h, rank = hashlib.sha256(), 0
        for tid in range(N):
            start = offsets['prefix_u8'] + tid*COMMON
            h.update(data[start:start+COMMON])
            if high[tid]:
                need(ranks[rank] == tid, 'suffix rank mismatch')
                j = offsets['suffix_u8'] + rank*EXTRA
                h.update(data[j:j+EXTRA])
                rank += 1
            else:
                h.update(bytes(EXTRA))
        need(rank == HIGH, 'unread tier suffix')
        addresses_sha = h.hexdigest()
        audit.update(high_ids=HIGH, high_mask_sha256=digest(high), implicit_suffixes=N-HIGH)
    checks = (hashes['mean_q5k'], hashes['decoder_q5k'], hashes['codebooks_q5k'], addresses_sha)
    need(checks == FITTED[groups], 'dictionary vs fitted arrays')
    return dict(**audit, expanded_address_sha256=addresses_sha)


def check_arm(tag, src, start, body, learned, sizes, bridge):
    cfg = readj(ROOT / 'recipes' / (tag+'.json'))
    tier = tag == 'tiered'
    fixed = HDR.size + len(learned)
    if tier:
        expected = bytearray(N*8)
        for tid in SPECIAL:
            struct.pack_into('<Q', expected, tid*8, FULL)
    else:
        expected = inflate(cfg['masks'], N*8)
    p = WORK / (tag+'.ople')
    with p.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as side:
        magic, n, width, groups, dim, ids, blocks = HDR.unpack_from(side)
        version = b'OPLE0002' if tier else b'OPLE0001'
        need((magic, n, width, dim) == (version, N, L*D, C), tag+' header')
        need(groups == (TIER_G if tier else G), tag+' group count')
        need(0 < ids <= N and ids <= blocks <= ids*L, tag+' counts')
        need(side[HDR.size:fixed] == learned, tag+' dictionary or addresses')
        off = fixed + ids*ENTRY.size
        need(len(side) == off+blocks*Q, tag+' length')
        masks = bytearray(N*8)
        seen, restored, last = 0, set(), -1
        for tid, mask in ENTRY.iter_unpack(side[fixed:off]):
            need(last < tid < N and 0 < mask <= FULL, tag+' order or mask')
            last = tid
            struct.pack_into('<Q', masks, 8*tid, mask)
            a = start + tid*L*Q
            if mask == FULL:
                restored.add(tid)
                need(side[off:off+L*Q] == src[a:a+L*Q], f'{tag} full row {tid}')
                off += L*Q
            else:
                for layer in range(L):
                    if (mask >> layer) & 1:
                        k = a+layer*Q
                        need(side[off:off+Q] == src[k:k+Q], f'{tag} block {tid}/{layer}')
                        off += Q
            seen += mask.bit_count()
        need(seen == blocks and off == len(side), tag+' restored payload coverage')
        need(masks == expected and SPECIAL <= restored, tag+' masks or control rows')
        if tier:
            need(len(side) == TIER_BYTES, 'tiered expected length')
        if tag == 'micro':
            need(ids == len(restored) == (TIER_BYTES-FIXED)//(ENTRY.size+Q*L), 'micro row cap')
        if tag in ('optic', 'tiered'):
            need(restored == SPECIAL and ids == len(SPECIAL), tag+' only control rows')
        if tag in ('frequency', 'restore'):
            need(ids == len(restored) == (ORIG//2-body-FIXED)//(12+Q*L), tag+' complete row count')
        if tag == 'restore':
            need(bridge <= restored, 'missing prior exact bridge rows')
        total = body+len(side)
        budget = ORIG*19//40 if tag == 'small' else ORIG//2
        need(total <= budget, tag+' matched E2C budget')
        info = dict(tag=tag, body=body, fixed=fixed, ids=ids, full=len(restored),
                    blocks=seen, sidecar=len(side), bytes=total, sha256=digest(side),
                    learned_sha256=digest(learned))
        for key, value in info.items():
            need(cfg[key] == value and sizes[key] == str(value), tag+' recipe/CSV '+key)
        saving = 100*(ORIG-total)/ORIG
        for record in (cfg, sizes):
            need(abs(float(record['saving_pct'])-saving) < 1e-11, tag+' percentage')
        return dict(**info, format=magic.decode(), saving_pct=saving, masks_checked=N, mask_sha256=digest(masks),
                    exact_payload_bytes=seen*Q, partial_ids=ids-len(restored),
                    bridge_rows_fully_preserved=len(restored & bridge),
                    headroom_bytes=budget-total, budget=budget)


def main():
    control = readj(REF / 'results/control.json')
    need(control['verified'] and control['bytes'] == ORIG, 'control record')
    depth = inflate(readj(REF / 'recipes/bridge.json')['depth_base64'], N)
    bridge = {j for j, v in enumerate(depth) if v == L}
    need(len(bridge) == 21984, 'bridge row count')
    sizes = {}
    for table in ('sizes', 'tier_sizes'):
        with (ROOT / 'results' / (table+'.csv')).open() as f:
            sizes.update({r['tag']: r for r in csv.DictReader(f)})
    learned = (WORK / 'dictionary.bin').read_bytes()
    tier = (WORK / 'tier_dictionary.bin').read_bytes()
    dictionary = check_dictionary(learned, G)
    tier_dictionary = check_dictionary(tier, TIER_G)
    with SRC.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as src:
        need(len(src) == control['decoded_bytes'] and digest(src) == SOURCE_SHA, 'original GGUF')
        start = ple(src, 0, 56, (L*D, N))
        need(start == 43352064 and start+N*L*Q <= len(src), 'original PLE extent')
        body = body_checks(src, start)
        arms = [check_arm(tag, src, start, body['bytes'], tier if tag == 'tiered' else learned,
                          sizes[tag], bridge) for tag in TAGS]
    totals = {a['tag']: a['bytes'] for a in arms}
    delta = totals['tiered']-totals['micro']
    need(0 <= delta < ENTRY.size+L*Q, 'micro/tiered matched budget')
    audit = dict(status='pass', formats=['OPLE0001', 'OPLE0002'], source_sha256=SOURCE_SHA,
                 tier_dictionary=tier_dictionary, tiered_minus_micro_bytes=delta,
                 source_ple_offset=start, control_record_bytes=ORIG, body=body, dictionary=dictionary,
                 control_rows_checked=len(SPECIAL), arms=arms,
                 scope='Verified byte identity of every stored Q5_K restoration, all OPLE0001/2 '
                 'dictionaries and addresses, masks, sizes, body digest, sentinel and frame coverage. '
                 'Uses the previous control record and body verification for decoded non-PLE content. '
                 'Does not rerun fitting, row selection, benchmark or numerical inference.')
    (ROOT / 'results/payload_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print('PASS', len(arms), 'arms,', sum(a['blocks'] for a in arms), 'exact Q5_K blocks')


if __name__ == '__main__':
    main()
