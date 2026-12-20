"""Build the shared E2C body. Every candidate must also ship its PLE sidecar.

Run from research/optic with BASE set and ../compact/runtime.sh already built.
Only the zero-ID row is preserved to satisfy the existing prefix reader. The
remaining embeddings come from the sidecar at inference. No PCA is embedded.
"""
from pathlib import Path
import base64
import json
import os
import subprocess
import sys
import tempfile
import zlib

import numpy as np

CP = Path(__file__).resolve().parents[1] / 'compact'
sys.path.insert(0, str(CP))
from blocks import build
from compact import N, PIN, sha
from independent_blocks import check
from ple import header

BODY_SHA256 = '007f80427d78b91a6bf8b306324e14dd070ab821c3e15037ce94649d06c369d6'


def main():
    src = Path(os.environ['BASE']) / 'Q4_0.gguf'
    out = Path('work/body.e2c')
    record = out.with_suffix('.json')
    out.parent.mkdir(exist_ok=True)
    if out.exists() or record.exists():
        if out.is_file() and record.is_file():
            data = json.loads(record.read_text())
            if (data['sha256'] == BODY_SHA256 == sha(out) and data['e2c'] == out.stat().st_size
                    and data['verification']['source_sha256'] == PIN == sha(src)
                    and data['verification']['status'] == 'pass' and data['byte_verified']):
                print('Verified cached body', out.stat().st_size)
                return
        raise FileExistsError('Stale work/body.e2c or work/body.json. Move aside before rebuilding.')
    tool = CP / 'work/distribute'
    if not tool.is_file():
        raise FileNotFoundError('Build ../compact/runtime.sh first')
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='verify-body-') as scratch:
        gguf = Path(scratch) / 'body.gguf'
        recipe = gguf.with_suffix('.json')
        packed = gguf.with_suffix('.e2c')
        depth = np.zeros(N, np.uint8)
        depth[0] = 35
        info = build(src, header(src), depth, gguf)
        recipe.write_text(json.dumps(dict(tag='body', file=info,
            depth_base64=base64.b64encode(zlib.compress(depth.tobytes(), 9)).decode())))
        report = check('body', src, gguf, recipe, None, None)
        if report['status'] != 'pass' or report['unchanged_tensors'] != 600:
            raise ValueError('Independent GGUF check failed')
        # The loader requires a directly mapped span longer than two pages.
        # Its raw prefix already includes the preceding bytes. Map one more
        # page of that prefix directly so even a 36-block PLE meets the limit.
        layout = gguf.with_suffix('.layout')
        lines = layout.read_text().splitlines(keepends=True)
        begin, end = map(int, lines[0].split())
        if end - begin != 36 * 176:
            raise ValueError('Unexpected PLE span')
        lines[0] = f'{begin - 4096} {end}\n'
        layout.write_text(''.join(lines))
        subprocess.run([tool, 'pack', gguf, packed, layout], check=True)
        subprocess.run([tool, 'verify', packed, gguf], check=True)
        result = dict(tag='body', e2c=packed.stat().st_size, sha256=sha(packed),
                      requires_ple_sidecar=True, byte_verified=True, verification=report)
        if result['sha256'] != BODY_SHA256:
            raise ValueError('Encoded E2C body differs from the measured build')
        packed.replace(out)
        record.write_text(json.dumps(result, indent=2) + '\n')
        print(record.read_text())


if __name__ == '__main__':
    main()
