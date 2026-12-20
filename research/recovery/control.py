"""Byte-matched control. Encode and decode the full original with the same E2C runtime."""
from common import *
from ple import header,TABLE,ROW
from compact import START
import subprocess,tempfile,shutil
def main():
    _,(_,tensors,_)=header(SRC)
    begin=START+tensors[TABLE][3];end=begin+N*ROW
    after=sorted((START+off,t) for _,_,t,off in tensors.values() if START+off>=end)
    assert after[0][0]==end and shutil.disk_usage('work').free>3100000000
    pack=CP/'work/distribute'
    with tempfile.TemporaryDirectory(dir='work') as dr:
        dst=Path(dr)/'original.e2c';layout=dst.with_suffix('.layout')
        with layout.open('w') as f:
            print(begin,end,file=f)
            for (a,t),(b,_) in zip(after,after[1:]+[(REF,None)]):
                print(t,a,b-a,file=f)
        subprocess.run([pack,'pack',SRC,dst,layout],check=True)
        subprocess.run([pack,'verify',dst,SRC],check=True)
        control=dict(bytes=dst.stat().st_size,sha256=digest(dst),decoded_bytes=REF,verified=True)
        print(control,flush=True)
        Path('results/control.json').write_text(json.dumps(control,indent=2)+'\n')
if __name__=='__main__':main()
