from pathlib import Path
import hashlib,struct,os,subprocess
import numpy as np,pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent
SRC=Path(os.environ['BASE']).resolve()
CORP=HERE/'corpus'
FILES={
 'train.conllu':('https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/r2.16/en_ewt-ud-train.conllu','3fb78e2b55482c8ee00caa653af436c88c9e5bc9a73ce26e4ae3ddc79d2b7e7b'),
 'dev.conllu':('https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/r2.16/en_ewt-ud-dev.conllu','531a54ff90d6ab12201c5a50c3e78e6ddac4de69abc4bce5d275d3cd29efe2b6'),
 'test.conllu':('https://raw.githubusercontent.com/UniversalDependencies/UD_English-PUD/r2.16/en_pud-ud-test.conllu','8c23ea47522ca67cca7d1783e536aaa11e01a4b28465b9c40b7d222bf64863d2'),
 'wiki.parquet':('https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet','e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7')}
def fetch():
 CORP.mkdir(exist_ok=True)
 for name,(url,h) in FILES.items():
  p=CORP/name
  if not p.exists():subprocess.run(['curl','--retry','3','-fsSL',url,'-o',str(p)],check=True)
  assert hashlib.sha256(p.read_bytes()).hexdigest()==h
def pud(name):
 return [x[9:].strip() for x in (CORP/(name+'.conllu')).read_text().splitlines() if x.startswith('# text = ')]
def tok(path,rows,tag):
 assert all('\n' not in x and x.strip() for x in rows)
 with open('logs/'+tag+'.tok','w') as f:
  b=subprocess.run(['work/tokenize',str(path)],input=('\n'.join(rows)+'\n').encode(),stdout=subprocess.PIPE,stderr=f,check=True).stdout
 ds=[];mask=[];i=0
 for _ in rows:
  n,ok=struct.unpack_from('<ii',b,i);i+=8
  ds.append(np.frombuffer(b,dtype='<i4',offset=i,count=n));mask.append(ok);i+=4*n
 assert i==len(b)
 return ds,np.array(mask)
if __name__=='__main__':
 fetch()
 source=SRC/'Q4_0.gguf'
 if not source.exists():source=SRC/'Q4_0.part'
 wiki=[l.strip() for x in pq.read_table(CORP/'wiki.parquet',columns=['text']).column('text').to_pylist() for l in x.splitlines() if l.strip()]
 out={}
 for tag,docs in [('ewt',pud('train')),('wiki',wiki)]:
  seq,ok=tok(source,docs,tag)
  counts=np.bincount(np.concatenate(seq),minlength=262144)
  print(tag,len(docs),counts.sum(),(counts>0).sum(),len(ok)-ok.sum(),flush=True)
  out[tag]=counts
 np.savez_compressed('work/train.npz',**out)
