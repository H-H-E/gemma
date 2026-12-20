"""Split-half language ranking and two count-matched controls."""
from pathlib import Path
from bisect import bisect_left
import struct
import numpy as np

WIDTH = np.array([6144]*15+[12288]*20)
START = WIDTH.cumsum() - WIDTH
LAYER = np.repeat(np.arange(35),WIDTH)
IDS = np.arange(len(LAYER))

def read_means(src):
    a = np.zeros((2,6,len(LAYER)), dtype=np.float64)
    with Path(src).open('rb') as f:
        for doc in range(96):
            seen = set()
            for _ in range(35):
                layer,d = struct.unpack('<ii', f.read(8))
                assert 0 <= layer < 35 and d==WIDTH[layer] and layer not in seen
                seen.add(layer)
                x = np.frombuffer(f.read(4*d),'<f4')
                assert len(x)==d and x.min()>=0 and abs(x.mean()-1)<1e-5
                start = START[layer]
                a[(doc//6)%2,doc%6,start:start+d] += x/8
        assert not f.read(1)
    return a.astype('<f4')

def select(means):
    a = means.astype(np.float64)
    assert a.shape==(2,6,337920)
    score = np.log((a[:,0,:]+.05)/(a[:,1:,:].max(axis=1)+.05)).min(axis=0)
    target = np.argsort(-score,kind='stable')[:1024]
    available = np.ones(len(IDS),bool)
    available[target] = False
    power = np.log(a.mean(axis=(0,1))+1e-12)
    pools = []
    for layer in range(35):
        q = IDS[available & (LAYER==layer)]
        pools.append(sorted(zip(power[q],q)))
    matched = []
    for j in target:
        pool = pools[LAYER[j]]
        idx = bisect_left(pool,(power[j],-1))
        if idx and (idx==len(pool) or power[j]-pool[idx-1][0] <= pool[idx][0]-power[j]):
            idx -= 1
        matched.append(pool.pop(idx)[1])
    rng = np.random.default_rng(64123)
    random = np.concatenate([
        rng.choice(IDS[available & (LAYER==i)],size=int((LAYER[target]==i).sum()),replace=False)
        for i in range(35)])
    groups = dict(target128=target[:128],target1024=target,
                  energy_control=np.array(matched),random_control=random)
    for g in [groups['energy_control'],random]:
        assert not np.intersect1d(g,target).size
        assert np.array_equal(np.sort(LAYER[g]), np.sort(LAYER[target]))
    return groups, score

def save(groups,dest):
    with Path(dest).open('w', encoding='utf8') as f:
        for name,g in groups.items():
            assert len(np.unique(g)) == len(g)
            f.write(name + ''.join(f' {LAYER[j]} {j-START[LAYER[j]]}' for j in g) + '\n')
