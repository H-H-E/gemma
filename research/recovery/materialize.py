"""Rebuild a recorded E2C and the three tiny optional adapters. Run after setup and init."""
from common import *
import sys,subprocess
def adapters():
    for tag,target in [('lean_lora','lean.lora'),('syllables','syllables.q4'),('guarded','guarded.q4')]:
        data=json.loads(Path('recipes/'+tag+'.json').read_text())
        blob=base64.b64decode(data['adapter_base64'],validate=True)
        assert len(blob)==data['bytes'] and hashlib.sha256(blob).hexdigest()==data['sha256']
        p=Path('work')/target
        if p.exists() and p.read_bytes()!=blob:raise ValueError('Unexpected adapter at '+str(p))
        if not p.exists():p.write_bytes(blob)

def restore(tag):
    if tag not in ('script','lean','adaptive','freq','impact','bridge'):raise ValueError(tag)
    recipe=Path('recipes/'+tag+'.json')
    info=json.loads(recipe.read_text())
    package=info['package']
    out=Path('work/'+tag+'.e2c')
    if not out.exists():
        gg=out.with_suffix('.gguf')
        layout=out.with_suffix('.layout')
        if not gg.exists():
            subprocess.run([sys.executable,CP/'blocks.py',SRC,recipe,gg],check=True)
        assert digest(gg)==info['file']['sha256'] and layout.exists()
        subprocess.run([sys.executable,CP/'independent_blocks.py',tag,'--model',gg,'--recipe',recipe,'--codes','work/pca.q5'],check=True)
        pack=CP/'work/distribute'
        partial=out.with_suffix('.e2c.partial')
        subprocess.run([pack,'pack',gg,partial,layout],check=True)
        subprocess.run([pack,'verify',partial,gg],check=True)
        assert digest(partial)==package['sha256']
        partial.replace(out)
    assert out.stat().st_size==package['bytes'] and digest(out)==package['sha256']
    print('Verified',out,package['bytes'])
if __name__=='__main__':
    adapters()
    for name in sys.argv[1:]:restore(name)
