"""Run the reconstructed intervention against an original GGUF or pinned E2M."""
import argparse,contextlib,csv,hashlib,os,subprocess,sys
from pathlib import Path
import numpy as np
from prepare import PAIRS,NAMES,HASHES,LANG,TEST
from masks import read_means,select,save
from reduce_results import summarize

ROOT = Path(__file__).resolve().parent
ORIGINAL = '31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132'
MAPPED = '580837cacfb36d1edf4930a8e707c699aa590fcd84923ac3ead09eb945eb4506'

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

@contextlib.contextmanager
def runtime(args):
    if args.gguf:
        path = args.gguf.resolve()
        assert digest(path)==ORIGINAL
        yield path,os.environ.copy()
        return
    stack = args.stack.resolve()
    sys.path.insert(0,str(stack))
    with contextlib.chdir(stack):
        from mapped_file import init
        assert digest(stack/'safe.e2m')==MAPPED
        with init('safe') as (env,*_):
            yield stack/'safe.e2m',env

def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--gguf',type=Path)
    group.add_argument('--stack',type=Path)
    parser.add_argument('--out',type=Path,default=Path('run'))
    args=parser.parse_args()
    out=args.out.resolve()
    fit=ROOT/'corpus/fit.txt'
    test=ROOT/'corpus/test.txt'
    assert digest(fit)==HASHES['fit'] and digest(test)==HASHES['test']
    lines=test.read_text().splitlines()
    labels=[(s,i) for i in TEST for s in LANG]
    for i,pair in enumerate(PAIRS):
        lines.extend(pair)
        labels.extend([('hans',i),('hant',i)])
    for i,(fmt,a,b) in enumerate(NAMES):
        lines.extend([fmt.format(a),fmt.format(b)])
        labels.extend([('mix',i),('latin',i)])
    assert len(lines)==len(labels)==104
    out.mkdir(exist_ok=False,parents=True)
    with (out/'manifest.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['doc','panel','index'])
        for j,p in enumerate(labels):
            w.writerow([j,*p])
    with (ROOT.parent/'results/chat.csv').open(encoding='utf8') as f:
        questions=[r['prompt'] for r in csv.DictReader(f)]
    assert len(questions)==20
    with runtime(args) as (path,env):
        (out/'source.txt').write_text((ORIGINAL if args.gguf else MAPPED)+'\n')
        def invoke(mode,rows,label,mask='masks.txt'):
            cmd=[str(ROOT/'probe'),str(path),mode,str(out/mask),str(out/label)]
            with (out/(label+'.log')).open('wb') as err:
                subprocess.run(cmd,env=env,check=True,stderr=err,cwd=ROOT,
                               input=('\n'.join(rows)+'\n').encode())
        invoke('fit',fit.read_text().splitlines(),'fit')
        means=read_means(out/'fit.f32')
        groups,score=select(means)
        np.savez_compressed(out/'means.npz',means=means,log_ratio=score)
        save(groups,out/'masks.txt')
        (out/'controls.txt').write_text('sham\nwrite\n')
        invoke('eval',lines[:6],'sham','controls.txt')
        invoke('eval',lines,'eval')
        invoke('chat',questions,'chat')
        summarize(out)

if __name__=='__main__':
    main()
