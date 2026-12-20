"""Stream-verify a variable-depth Gemma 4 E2B GGUF without running the model.

BASE=/path/to/stack python independent_blocks.py TAG
Any depth schedule is accepted within the pinned architecture. Compares PCA
bytes to the supplied cache when present. The PCA fit itself is not recomputed.
"""
import argparse
import base64
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import struct
import zlib

from independent import CHUNK, HERE, N, PIN, Reader, need

PLE = 'per_layer_token_embd.weight'
TIED = 'token_embd.weight'
WIDTH, DEPTH, Q = 256, 35, 176
ROW = Q*DEPTH
BASIS_SIZE = Q*DEPTH*(WIDTH+1)  # one 8,960-vector and 8,960 vectors of length 256


def decode_depth(cfg):
    data = base64.b64decode(cfg['depth_base64'], validate=True)
    stream = zlib.decompressobj()
    depth = stream.decompress(data, N+1)
    need(stream.eof and not stream.unused_data and len(depth) == N, 'invalid recipe length')
    need(depth[0] == DEPTH and max(depth) <= DEPTH, 'invalid depth or token-0 row')
    return depth


def extension(b, key, n):
    need(b.string() == key and b.unpack('IIQ') == (9, 0, n), 'expected '+key.decode())
    return b.get(n)


def read_header(a, b, depth, pca, reference):
    need(b.unpack('4sIQQ') == (b'GGUF', 3, 601, 57+int(pca)), 'target header')
    for key, (kind, element, n, payload) in a.meta.items():
        need(b.string() == key.encode() and b.unpack('I') == (kind,), 'metadata field '+key)
        if kind == 9:
            need(b.unpack('IQ') == (element, n), 'metadata type/length '+key)
        if element == 8:
            for word in payload:
                need(b.string() == word, 'metadata value '+key)
        else:
            need(b.get(len(payload)) == payload, 'metadata value '+key)

    directory = extension(b, b'gemma4.ple_prefix.v1', 8*N)
    pos = 0
    for token, (offset, count) in enumerate(struct.iter_unpack('<II', directory)):
        need(offset == pos and count == depth[token], 'directory token '+str(token))
        pos += count + int(pca and count < DEPTH)
    blocks = pos + (pos & 1)
    if pca:
        aux = extension(b, b'gemma4.ple_basis.v1', BASIS_SIZE)
        if reference:
            need(aux == reference.get(BASIS_SIZE), 'mean or basis differs from PCA cache')

    offsets = {}
    for name, (_, kind, shape, size) in a.rows.items():
        need(b.string() == name.encode(), 'tensor name '+name)
        if name == PLE:
            need((kind, shape, size) == (13, (8960, N), ROW*N), 'source PLE')
            shape = (WIDTH, blocks)
        need(b.unpack('I') == (len(shape),) and b.unpack('Q'*len(shape)) == shape,
             'shape '+name)
        q, offset = b.unpack('IQ')
        need(q == kind, 'quantizer '+name)
        offsets[name] = offset
    b.align()
    b.start = b.f.tell()
    return offsets, blocks


def check_blocks(a, b, depth, pca, reference, blocks):
    # Directory already checked independently. Read contiguous target bytes
    # in token order rather than seeking to offsets supplied by the packer.
    per = CHUNK//ROW
    start = b.f.tell()
    for lo in range(0, N, per):
        hi = min(N, lo+per)
        raw = a.get((hi-lo)*ROW)
        codes = reference.get((hi-lo)*Q) if reference else None
        for token in range(lo, hi):
            n = depth[token]
            pos = (token-lo)*ROW
            if n:
                need(raw[pos:pos+n*Q] == b.get(n*Q), 'prefix mismatch '+str(token))
            if pca and n < DEPTH:
                code = b.get(Q)
                if codes is not None:
                    j = (token-lo)*Q
                    need(code == codes[j:j+Q], 'PCA code mismatch '+str(token))
    padding = (sum(depth) + int(pca)*(N-depth.count(DEPTH))) % 2
    need(b.get(Q*padding) == bytes(Q*padding), 'nonzero Q5_K block padding')
    need(b.f.tell()-start == blocks*Q, 'block count')
    return padding


def check(tag, source, path, recipe, cache, cache_record):
    cfg = json.loads(recipe.read_text())
    need(cfg['tag'] == tag, 'tag mismatch')
    depth = decode_depth(cfg)
    pca = cfg['file']['pca']
    need(isinstance(pca, bool), 'recipe PCA flag')
    retained = depth.count(DEPTH)
    with ExitStack() as files:
        def reader(path):
            return Reader(files.enter_context(path.open('rb')))
        reference = None
        if pca and cache.is_file():
            reference = reader(cache)
            need(reference.size == BASIS_SIZE + N*Q, 'PCA cache size')
        a, b = reader(source), reader(path)
        a.header()
        need(a.rows[TIED][1:] == (12, (1536, N), 864*N), 'tied table')
        need(a.meta['tokenizer.ggml.tokens'][:3] == (9, 8, N), 'original tokenizer')
        offsets, blocks = read_header(a, b, depth, pca, reference)
        other_bytes = 0
        for name in a.order:
            offset, _, _, size = a.rows[name]
            need(a.f.tell() == a.start+offset and b.f.tell() == b.start+offsets[name],
                 'offset '+name)
            if name == PLE:
                padding = check_blocks(a, b, depth, pca, reference, blocks)
            else:
                for i in range(0, size, CHUNK):
                    length = min(size-i, CHUNK)
                    need(a.get(length) == b.get(length), 'changed tensor '+name)
                other_bytes += size
            a.align()
            b.align()
        need(a.finish() == PIN, 'source hash')
        observed = dict(ids=N, distinct_retained=retained, blocks=blocks,
                        bytes=b.size, header=b.start, sha256=b.finish(), pca=pca)
        need(observed == cfg['file'], 'recipe file mismatch')
        saved = ROW*N - Q*blocks
        need(a.size-b.size == saved-(b.start-a.start), 'file size accounting')
        extras = {}
        if pca:
            extras.update(pca_basis_and_mean_exact=bool(reference),
                          pca_codes_exact=(N-retained if reference else None))
            if reference:
                digest = reference.finish()
                extras['pca_cache_sha256'] = digest
                if cache_record and cache_record.is_file():
                    record = json.loads(cache_record.read_text())
                    need(record['sha256'] == digest and record['bytes'] == reference.size,
                         'PCA reference does not match its record')
                    extras['pca_cache_record_verified'] = True
            else:
                extras['limitation'] = 'PCA cache unavailable, basis and code contents unchecked'
        return dict(tag=tag, status='partial' if pca and not reference else 'pass',
                    source_sha256=PIN, source_bytes=a.size, file=observed,
                    unchanged_metadata=len(a.meta), unchanged_tensors=len(a.rows)-1,
                    unchanged_tensor_bytes=other_bytes, tied_rows_exact=N,
                    directories_checked=N, depth_histogram=dict(sorted(Counter(depth).items())),
                    exact_prefix_blocks=sum(depth), code_blocks=N-retained if pca else 0,
                    padding_blocks=padding, ple_bytes_saved=saved,
                    header_bytes_added=b.start-a.start, bytes_saved=a.size-b.size, **extras)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag')
    ap.add_argument('--source', type=Path,
                    default=Path(os.environ.get('BASE', HERE.parents[2]/'stack'))/'Q4_0.gguf')
    ap.add_argument('--model', type=Path)
    ap.add_argument('--recipe', type=Path)
    ap.add_argument('--codes', type=Path, help='PCA reference cache, defaults to work/pca.q5')
    ap.add_argument('--cache-record', type=Path, help='Expected PCA cache hash and size')
    args = ap.parse_args()
    tag = args.tag
    if args.codes and not args.codes.is_file():
        ap.error('missing explicit PCA cache')
    if args.cache_record and not args.cache_record.is_file():
        ap.error('missing explicit PCA cache record')
    report = check(tag, args.source, args.model or HERE/'work'/(tag+'.gguf'),
                   args.recipe or HERE/'recipes'/(tag+'.json'), args.codes or HERE/'work/pca.q5',
                   args.cache_record or (None if args.codes else HERE/'results/pca.json'))
    print(json.dumps(report, indent=2))
    if report['status'] != 'pass':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
