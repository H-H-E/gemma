"""A single centroid with the same original rows as the fixed finalist."""
from pathlib import Path
import json,os,subprocess,sys
from compact import encode_mask,sha
from trace import masks
from ple import build,header,ROW

def main():
    src=Path(os.environ['BASE'])/'Q4_0.gguf'
    path=Path('work/mean12.gguf')
    mask=masks('pu_12_0')
    coeff=Path('work/pca.q5')
    assert sha(coeff)==json.loads(Path('results/pca.json').read_text())['sha256']
    with coeff.open('rb') as f:
        centroid=f.read(ROW)
    cfg=Path('recipes/mean12.json')
    info=build(src,header(src),mask,path,centroid)
    out=dict(tag='mean12',file=info,ple_lsb_base64=encode_mask(mask),centroid=True)
    if cfg.exists():
        assert json.loads(cfg.read_text())==out
    else:
        cfg.write_text(json.dumps(out,indent=2)+'\n')
    print(info,flush=True)
    if '--score' in sys.argv:
        env=dict(os.environ,LD_LIBRARY_PATH=str(Path('work/reader').resolve())+':'+os.environ.get('LD_LIBRARY_PATH',''))
        with open('logs/mean12.measure','w') as log:
            subprocess.run(['work/measure',str(path),'results/mean12'],stderr=log,env=env,check=True)

if __name__=='__main__':main()
