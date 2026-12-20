"""Small deterministic checks of Lloyd assignment, ICD and the gate metric."""
from fit import *
rng=np.random.default_rng(894)
n=21
book=rng.normal(size=(G,256,4)).astype('f4')
z=rng.normal(size=(n,R)).astype('f4')
c=nearest(z,book)
targets=z.reshape(n,G,4)
d2=((targets[:,:,None,:]-book[None,:,:,:])**2).sum(3)
assert np.max(np.take_along_axis(d2,c[:,:,None],axis=2).squeeze(2)-d2.min(2))<3e-5
a=rng.normal(size=(R,R)).astype('f4')
A=np.ascontiguousarray(a.T@a/R+np.eye(R,dtype='f4'))
m=np.full(n,G,'u1');m[1::2]=G-12
c[1::2,-12:]=0
old=c.copy()
updated,init,end=optimize(c,z,book,A,m)
assert end<=init and not c[1::2,-12:].any()
for i in range(3):
    yi=old[i].copy()
    h=book[np.arange(G),yi].copy().ravel()
    for _ in range(2):
        for j in range(m[i]):
            sl=slice(j*4,j*4+4)
            r=h-z[i]
            r[sl]=-z[i,sl]
            cc=book[j].astype('f8')
            loss=(cc*(cc@A[sl,sl])).sum(1)+2*cc@(A[sl]@r)
            yi[j]=np.argmin(loss);h[sl]=cc[yi[j]]
    assert np.array_equal(c[i],yi)
w=rng.normal(size=(17,8));g=rng.normal(size=(30,8));x=rng.normal(size=8)
measured=np.mean(((g*x@w.T)**2).sum(1))
predicted=x@((w.T@w)*(g.T@g/len(g)))@x
assert np.isclose(measured,predicted,rtol=1e-12)
print('nearest, masked two-sweep ICD, gated quadratic all pass',updated,init,end)
