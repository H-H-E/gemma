"""Send one independent text-only chat per line through the measured CPU path."""
from common import *
import sys,subprocess,tempfile
def run(tag,prompts):
    if tag not in ('orig','script','lean','adaptive','freq','impact','bridge','lean_lora','guarded','syllables','bridge_guarded'):
        raise SystemExit('Choose orig, script, lean, adaptive, freq, impact, bridge, lean_lora, guarded, syllables or bridge_guarded')
    if not prompts or any(not s.strip() or '\t' in s for s in prompts):
        raise SystemExit('One nonempty prompt per line. Tabs are not supported.')
    special=tag in ('guarded','syllables','bridge_guarded')
    core='lean' if tag=='lean_lora' or special else tag
    if tag=='bridge_guarded':core='bridge';tag='guarded'
    model=SRC if tag=='orig' else Path('work/'+core+'.e2c')
    adapter='work/'+tag+'.q4' if special else ('work/lean.lora' if tag=='lean_lora' else '-')
    with tempfile.TemporaryDirectory(dir='work') as d:
        prefix=d+'/out'
        executable='work/special' if special else 'work/score_model'
        text=''.join(('' if special else 'Q\t')+s+'\n' for s in prompts)
        with open('logs/demo.log','w') as f:
            subprocess.run([executable,model,adapter,prefix],input=text.encode(),stderr=f,check=True)
        r=read(prefix+('.csv' if special else '.chat.csv'))
        assert len(r)==len(prompts)
        for t in r:
            print(json.dumps(dict(reply=bytes.fromhex(t['reply_hex']).decode('utf8','replace'),stopped=bool(int(t['stopped']))),ensure_ascii=False))
if __name__=='__main__':run(sys.argv[1],sys.stdin.read().splitlines())
