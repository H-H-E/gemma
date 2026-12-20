"""Build, benchmark and publish an exact regeneration recipe per mask."""
from compact import Model,decode_mask
from pathlib import Path
import json,os,sys,subprocess
from data import SRC

def run(m,tag):
    config=json.loads(Path('work/masks/'+tag+'.json').read_text())
    mask=decode_mask(config['mask_lsb_base64'])
    path=Path(f'work/{tag}.gguf')
    config['file']=m.build(mask,path)
    Path('recipes').mkdir(exist_ok=True)
    Path(f'recipes/{tag}.json').write_text(json.dumps(config,indent=2)+'\n')
    print(tag,config['file'],flush=True)
    with open(f'logs/{tag}.measure','w') as log:
        subprocess.run(['work/measure',str(path),'results/'+tag],stderr=log,check=True)
    print(tag,'completed',flush=True)
    if os.environ.get('RETAIN','all') not in ('all',tag):
        path.unlink()

if __name__=='__main__':
    m=Model(SRC/'Q4_0.gguf')
    for tag in sys.argv[1:]: run(m,tag)
