"""Separate pruning, matched E2C, and package vs source checkpoint reductions."""
from common import *
def compute():
    a=json.loads(Path('results/control.json').read_text())
    old=json.loads((CP/'results/transport/pu_12_0.json').read_text())
    ec=a['bytes']
    assert a['verified'] and a['decoded_bytes']==REF
    rows=[]
    for name in ['orig','old','freq','impact','adaptive','script','lean','lean_lora','syllables','guarded','bridge','bridge_guarded']:
        plus={'lean_lora':'lean_lora','syllables':'syllables','guarded':'guarded','bridge_guarded':'guarded'}.get(name)
        base=('bridge' if name=='bridge_guarded' else 'lean') if plus else name
        extra=0 if not plus else json.loads(Path('recipes/'+plus+'.json').read_text())['bytes']
        if base=='orig':n,raw,pkg=N,REF,ec
        elif base=='old':n,raw,pkg=int(oldmask().sum()),old['gguf'],old['e2c']
        else:
            c=json.loads(Path('recipes/'+base+'.json').read_text())
            n,raw,pkg=c['file']['distinct_retained'],c['file']['bytes'],c['package']['bytes']
        assert raw-pkg==REF-ec
        raw+=extra;pkg+=extra
        rows.append(dict(tag=name,exact_rows=n,adapter_bytes=extra,gguf_bytes=raw,e2c_bytes=pkg,
                     saved_raw_pct=round(100*(1-raw/REF),6),saved_same_codec_pct=round(100*(1-pkg/ec),6),
                     saved_vs_download_pct=round(100*(1-pkg/REF),6),same_codec_headroom=ec//2-pkg,
                     evaluation='model plus separately measured adapter' if plus else 'measured package'))
    return rows
if __name__=='__main__':
    rows=compute()
    save(rows,'results/storage.csv')
    for row in rows:print(row['tag'],row['e2c_bytes'],row['saved_same_codec_pct'],row['saved_vs_download_pct'])
