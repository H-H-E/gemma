"""Emit the 136+34 CPU baseline and an equally small restoration candidate."""
from pack import *
from control_ids import SPECIAL
NTOP=110411
def build(replay=False):
    base=bodybytes()
    path=Path('work/tiered.ople');learned=Path('work/tier_dictionary.bin')
    if not replay:
        q=Path('work/tier')
        cycle=json.loads(Path('results/tier_fit.json').read_text())['selected_cycle']
        if cycle:
            with np.load(q/f'cycle{cycle}.npz') as a:mu,b,cb,codes=[a[k] for k in ('muq','bq','cbq','codes')]
        else:
            with np.load(q/'basis.npz') as a:mu,b=a['muq'],a['bq']
            cb=np.load(q/'books.npy');codes=np.load(q/'codes.npy')
        high=np.load(q/'high.npy')
        ix=np.flatnonzero(high).astype('<u4')
        assert len(ix)==NTOP and not high[SPECIAL].any() and not codes[~high.astype(bool),136:].any()
        with learned.open('wb') as f:
            for a in (mu,b,cb,codes[:,:136],ix,codes[ix,136:]):f.write(a.tobytes())
    size=(8960*681+170*1024)//256*176+N*136+38*NTOP
    assert learned.stat().st_size==size
    src=np.memmap(SRC,'u1','r',offset=43352064,shape=(N,6160))
    with path.open('wb') as f:
        f.write(struct.pack('<8s6I',b'OPLE0002',N,8960,170,4,24,24*35))
        f.write(learned.read_bytes())
        for j in sorted(SPECIAL):f.write(struct.pack('<IQ',j,FULL))
        src[np.sort(SPECIAL)].tofile(f)
    b=path.stat().st_size
    assert b==32+size+24*6172
    info=dict(tag='tiered',body=base,fixed=size+32,ids=24,full=24,blocks=840,sidecar=b,bytes=base+b,
              saving_pct=100*(1-(b+base)/ORIG),sha256=digest(path),learned_sha256=digest(learned))
    print(info)
    rec=Path('recipes/tiered.json')
    if replay:
        assert json.loads(rec.read_text())==info
        return
    rec.write_text(json.dumps(info,indent=2)+'\n')
    from select_rows import resources,top,whole
    raw,risk,_=resources()
    # Spend only the difference between the single-rate and two-rate sidecars.
    # 24 mandatory special rows, then high-priority rows in descending risk.
    cheap=whole(top(risk,(b-FIXED)//6172))
    small=writemodel('micro',cheap,base)
    assert small['sidecar']<=b
    save([info,small],'results/tier_sizes.csv')
if __name__=='__main__':build('--replay' in sys.argv)
