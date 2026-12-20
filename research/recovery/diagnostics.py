from common import *
def mask(tag):
    if tag=='old':return oldmask()
    a=json.loads(Path('recipes/'+tag+'.json').read_text())
    return np.frombuffer(zlib.decompress(base64.b64decode(a['depth_base64'])),'u1')==35
def contrasts():
    kl=np.array([float(x['kl_nats']) for x in read('results/impact.csv')])
    ids=np.array([int(x['id']) for x in read('results/impact.csv')])
    base=mask('old')
    for tag in ['old','freq','impact','adaptive','script','lean','bridge']:
        m=mask(tag)
        yield dict(tag=tag,exact=int(m.sum()),new_vs_old=int((m&~base).sum()),demoted=int((~m&base).sum()),
                   exact_scanned=int(m[ids].sum()),sum_kl_covered_pct=round(100*float(kl[m[ids]].sum()/kl.sum()),5))
def exposure(group,tag):
    # Only teacher-forced inputs are assessed. No statistical independence assumed.
    base=read('results/'+group+'/orig.loss.csv')
    run=read('results/'+group+'/'+tag+'.loss.csv')
    assert len(base)==len(run)
    m=mask(tag);seen=set();all_docs=set();hit=equal=0;peak=0.;misses=0
    for a,b in zip(base,run):
        assert all(a[k]==b[k] for k in ('doc','pos','input','target'))
        d=a['doc']
        all_docs.add(d)
        if not m[int(a['input'])]:seen.add(d);misses+=1
        if d not in seen:
            hit+=1
            drift=abs(float(b['nll'])-float(a['nll']))
            peak=max(peak,drift)
            equal+=int(a['top']==b['top'])
    return dict(group=group,tag=tag,docs=len(all_docs),all_inputs_exact=len(all_docs-seen),positions=len(base),compressed_inputs=misses,
                positions_with_exact_history=hit,top_matching_there=equal,max_abs_nll_drift_there=peak)
if __name__=='__main__':
    save(list(contrasts()),'results/selection.csv')
    rows=[]
    for g in ['dev','blind1','blind2','blind3']:
        for t in (['bridge','lean'] if g=='blind3' else ['old','freq','impact','adaptive','script','lean']):
            f=Path('results')/g/(t+'.time.csv')
            if f.exists() and f.stat().st_size:rows.append(exposure(g,t))
    save(rows,'results/exposure.csv')
