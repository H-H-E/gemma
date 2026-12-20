"""Generate with a verified local model, no dependence on the source GGUF at runtime."""
from pathlib import Path
import hashlib,csv,subprocess,argparse,os,sys,json,tempfile
here=Path(__file__).resolve().parent
os.chdir(here)
def check(path,expected):
    with Path(path).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise ValueError(f'Unverified model file {path}')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices='spread restore tier_restore small micro optic tiered frequency'.split())
    tag=p.parse_args().tag
    model=Path('work/body.e2c')
    side=Path('work')/(tag+'.ople')
    check(model,json.loads(Path('results/body.json').read_text())['sha256'])
    extended=tag=='tier_restore'
    rec=Path('third/model.json') if extended else Path('recipes/'+tag+'.json')
    check(side,json.loads(rec.read_text())['sha256'])
    rows=sys.stdin.read().splitlines()
    if not rows or not all(x.strip() for x in rows):raise ValueError('Provide one nonempty prompt per line.')
    prompts=''.join('Q\t'+x+'\n' for x in rows)
    with tempfile.TemporaryDirectory(dir='work') as d,open('logs/demo.log','w') as log:
        prefix=d+'/demo'
        subprocess.run(['work/third_diagnostic' if extended else 'work/diagnostic',model,side,prefix],input=prompts.encode(),stderr=log,check=True)
        with open(prefix+'.chat.csv') as f:answers=list(csv.DictReader(f))
    assert len(answers)==len(rows)
    for r in answers:
        print(json.dumps(dict(reply=bytes.fromhex(r['reply_hex']).decode('utf8','replace'),
                              stopped=r['stopped']=='1',tokens=int(r['generated'])),ensure_ascii=False))
if __name__=='__main__':main()
