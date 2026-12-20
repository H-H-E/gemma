import concurrent.futures as cf,os,subprocess,hashlib,time
from pathlib import Path
url="https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-Q4_0.gguf"
n=3041378400
d=Path(os.environ.get('BASE','work/base'))/'Q4_0.gguf'
d.parent.mkdir(exist_ok=True,parents=True)
q=d.with_suffix('.part')
if d.exists():
 with d.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 if h!='31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132':
  raise ValueError('Existing checkpoint has the wrong digest')
 print('Source verified',h)
 raise SystemExit(0)

fd=os.open(q,os.O_CREAT|os.O_WRONLY,0o644)
os.ftruncate(fd,n)
size=16<<20
def chunk(i):
 j=min(i+size,n)-1
 for attempt in range(5):
  w=subprocess.run(['curl','--max-time','90','-fsSL','-r',f'{i}-{j}',url],capture_output=True)
  if len(w.stdout)==j-i+1 and not w.returncode:
   assert os.pwrite(fd,w.stdout,i)==j-i+1
   return
  print(i,w.returncode,len(w.stdout),w.stderr[:90],flush=True)
  time.sleep(1+attempt)
 raise RuntimeError(i)
with cf.ThreadPoolExecutor(7) as pool:
 for i,_ in enumerate(pool.map(chunk,range(0,n,size))):
  if i%18==0: print('parts',i,'time',time.time(),flush=True)
os.close(fd)
with q.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
if h!='31d3a3c630d4e71a7416498c42660dd3805066948acaec76a47e1ffac7010132': raise ValueError(h)
q.rename(d);print(h)
