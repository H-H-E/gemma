"""Recover the bitset that strict inference must check from its frozen recipe."""
from pathlib import Path
import json,base64
import sys
tag=Path(sys.argv[1]).stem
assert tag in ('reserved','reserved_plus')
cfg=json.loads(Path(f'recipes/{tag}.json').read_text())
raw=base64.b64decode(cfg['ple_lsb_base64'],validate=True)
assert len(raw)==32768 and sum(x.bit_count() for x in raw)==cfg['file']['distinct_retained']
Path(f'work/{tag}.guard').write_bytes(raw)
