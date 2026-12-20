"""Validate custom PLE GGUF against pinned source and frozen mask, without inference.

Use BASE=/path/to/stack python independent_ple.py hot32. No packer imports.
The independent source reader checks GGUF v3, expected quantizers and alignment.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import struct

from independent import CHUNK, HERE, N, PIN, Reader, need

PLE = 'per_layer_token_embd.weight'
TIED = 'token_embd.weight'
INDEX = b'gemma4.ple_index.v1'
STRIDE = 8960 // 256 * 176  # 35 Q5_K blocks


def target_header(a, b, kept):
    """Verify all original fields in wire order plus the one byte-array extension."""
    k = len(kept)
    need(b.unpack('4sIQQ') == (b'GGUF', 3, 601, 57), 'unexpected target header')
    for key, (kind, element, n, payload) in a.meta.items():
        need(b.string() == key.encode() and b.unpack('I') == (kind,), 'metadata key/type '+key)
        if kind == 9:
            need(b.unpack('IQ') == (element, n), 'metadata sub-type or length '+key)
        if element == 8:
            for word in payload:
                need(b.string() == word, 'metadata payload '+key)
        else:
            need(b.get(len(payload)) == payload, 'metadata payload '+key)
    need(b.string() == INDEX and b.unpack('IIQ') == (9, 0, 4*N), 'invalid index field')
    routes = b.get(4*N)
    rank = 0
    for token, (route,) in enumerate(struct.iter_unpack('<I', routes)):
        hot = rank < k and kept[rank] == token
        need(route == (rank if hot else k), 'wrong route for token '+str(token))
        rank += int(hot)
    need(rank == k, 'incomplete rank map')

    # All tensor descriptors must match aside from physical offsets and PLE height.
    b.rows = {}
    for name, (_, kind, dims, size) in a.rows.items():
        need(b.string() == name.encode(), 'descriptor name '+name)
        need(b.unpack('I') == (len(dims),), 'ndim '+name)
        if name == PLE:
            need((kind, dims, size) == (13, (8960, N), STRIDE*N), 'source PLE')
            dims = (8960, k+2-k%2)
            size = STRIDE * (k+2-k%2)
        need(b.unpack('Q'*len(dims)) == dims, 'shape '+name)
        q, offset = b.unpack('IQ')
        need(q == kind, 'quantizer '+name)
        b.rows[name] = (offset, q, dims, size)
    b.align()
    b.start = b.f.tell()


def check(tag, source, path, recipe):
    cfg = json.loads(recipe.read_text())
    need(cfg['tag'] == tag, 'recipe tag')
    mask = base64.b64decode(cfg['ple_lsb_base64'], validate=True)
    need(len(mask)*8 == N, 'mask length')
    kept = [t for t in range(N) if mask[t//8] & (1 << (t%8))]
    k = len(kept)
    need(kept[:512] == list(range(512)) and k+2-k%2 <= N, 'invalid mask')

    with source.open('rb') as f, path.open('rb') as g:
        a, b = Reader(f), Reader(g)
        a.header()
        need(a.rows[TIED][1:] == (12, (1536, N), 864*N), 'tied table')
        need(a.meta['tokenizer.ggml.tokens'][:3] == (9, 8, N), 'source vocabulary')
        target_header(a, b, kept)
        other_bytes = 0
        for name in a.order:
            offset, _, _, size = a.rows[name]
            need(f.tell() == a.start+offset and g.tell() == b.start+b.rows[name][0],
                 'offset '+name)
            if name == PLE:
                # Stream the entire source for its SHA-256; inspect every retained row.
                rank = 0
                block = CHUNK//STRIDE
                for i in range(0, N, block):
                    end = min(i+block, N)
                    data = a.get((end-i)*STRIDE)
                    while rank < k and kept[rank] < end:
                        j = (kept[rank]-i)*STRIDE
                        need(data[j:j+STRIDE] == b.get(STRIDE), 'row '+str(rank))
                        rank += 1
                need(rank == k, 'row count')
                need(b.get((2-k%2)*STRIDE) == bytes((2-k%2)*STRIDE), 'nonzero shared row or padding')
            else:
                for i in range(0, size, CHUNK):
                    length = min(CHUNK, size-i)
                    need(a.get(length) == b.get(length), 'changed bytes '+name)
                other_bytes += size
            a.align()
            b.align()
        original, compact = a.finish(), b.finish()
        need(original == PIN, 'source hash')
        observed = dict(ids=N, distinct_retained=k, rows=k+2-k%2, bytes=b.size,
                        header=b.start, sha256=compact)
        need(cfg['file'] == observed, 'target file differs from recipe')
        removed = N-k-2+k%2
        need(a.size-b.size == STRIDE*removed-(b.start-a.start), 'byte accounting')
        return dict(tag=tag, status='pass', source_sha256=original, source_bytes=a.size,
                    source_slots=a.slots, retained_slots=a.slots-removed*8960,
                    slots_removed=removed*8960, file=observed,
                    unchanged_metadata=len(a.meta), unchanged_tensors=len(a.rows)-1,
                    unchanged_tensor_bytes=other_bytes, tied_rows_exact=N,
                    ple_retained_rows_exact=k, ple_row_bytes=STRIDE,
                    ple_routes_checked=N, shared_zero_row=k, shared_token_count=N-k,
                    unreferenced_zero_row=(k+1 if k%2==0 else None), ple_bytes_saved=removed*STRIDE,
                    header_bytes_added=b.start-a.start, bytes_saved=a.size-b.size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--source', type=Path,
                        default=Path(os.environ.get('BASE', HERE.parents[2]/'stack'))/'Q4_0.gguf')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--recipe', type=Path)
    args = parser.parse_args()
    tag = args.tag
    print(json.dumps(check(tag, args.source, args.model or HERE/'work'/(tag+'.gguf'),
                           args.recipe or HERE/'recipes'/(tag+'.json')), indent=2))


if __name__ == '__main__':
    main()
