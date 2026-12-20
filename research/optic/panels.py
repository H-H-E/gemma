"""Prepare teacher-forced text and generation files without reference answers."""
from common import *
import sys
if __name__=='__main__':
    if sys.argv[1]=='dev':
        f=ROOT/'synthetic/dev.tsv'
        wanted=json.loads((ROOT/'results/dev/selected.json').read_text())
        byid={r['id']:r for r in read(f)}
        p=[byid[x] for x in wanted]
        # Development only. Matched schedule is identical to earlier recovery dev.
        out=''.join('T\t'+r['text']+'\n' for r in p)
    elif sys.argv[1]=='stress':
        out=''.join('T\t'+r['text']+'\n' for r in read('stress/texts.tsv'))
        out+=''.join('Q\t'+r['prompt']+'\n' for r in read('stress/prompts.tsv'))
    else:raise ValueError
    sys.stdout.write(out)
