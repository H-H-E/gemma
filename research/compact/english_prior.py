"""Compute an independent prior over Gemma vocabulary using wordfreq. Does not read test material."""
import wordfreq,subprocess,pathlib, numpy as np,itertools,gc
def main():
 priors=[]
 f=open('logs/eng-run.log','wb')
 for lang in ['en']:
  names=wordfreq.get_frequency_dict(lang)
  target='work/english-counts.tmp'
  with subprocess.Popen(['work/freq',target],stdin=subprocess.PIPE,stderr=f,text=True,encoding='utf8') as p:
   for term,v in itertools.islice(names.items(),240000):
    if not term or not term.isprintable() or any(c in term for c in '\t\r\n'):continue
    words=[(term,1)] if lang in ('ja','zh') else [(' '+term,.75),(term,.18),(' '+term.capitalize(),.05),(term.capitalize(),.02)]
    for x,q in words:print('%.12g'%(q*v),x,sep='\t',file=p.stdin)
   p.stdin.close();assert p.wait()==0
  a=np.fromfile(target,dtype='<f8');assert a.shape==(262144,) and a.sum()>0
  priors.append(a/a.sum());print(lang,len(names),(a>0).sum(),flush=True)
  wordfreq.get_frequency_dict.cache_clear() if hasattr(wordfreq.get_frequency_dict,'cache_clear') else None
  del names;gc.collect()
 pathlib.Path('work/english-counts.tmp').unlink()
 a=np.array(priors);np.savez('work/eng.npz',peak=a.max(axis=0),avg=a.mean(axis=0))
 print('zero',sum(a.max(axis=0)==0))
if __name__=='__main__':main()
