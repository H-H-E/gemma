from common import *
core,code,eng,freq=corpus()
cold=np.flatnonzero(~oldmask())
ranked=cold[np.argsort(-freq[cold],kind='stable')]
chosen=ranked[:6144]
np.savetxt('work/shortlist.txt',chosen,fmt='%d')
assert len(chosen)==6144 and (freq[chosen]>0).all()
print(len(chosen),len(np.unique(chosen)),freq[chosen].min())
