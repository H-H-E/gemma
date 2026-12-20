#!/bin/bash
set -euo pipefail
tag="${1:?provide a recipe tag}"
path="work/$tag"
test -e "$path.gguf" && test -e "$path.layout"
mkdir -p results/transport
if [[ ! -e "$path.e2c" ]]; then
    work/distribute pack "$path.gguf" "$path.e2c" "$path.layout"
fi
work/distribute verify "$path.e2c" "$path.gguf"
python - "$tag" <<'PY'
from compact import sha
from pathlib import Path
import sys,json
tag=sys.argv[1]
p=Path(f'work/{tag}.e2c')
cfg=json.loads(Path(f'recipes/{tag}.json').read_text())
assert sha(p.with_suffix('.gguf'))==cfg['file']['sha256']
result=dict(tag=tag,gguf=cfg['file']['bytes'],e2c=p.stat().st_size,sha256=sha(p),byte_verified=True)
Path(f'results/transport/{tag}.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
PY
