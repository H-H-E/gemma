"""Inspect the known historical ZIPs without extracting or executing them."""
import argparse,csv,hashlib,sys,zipfile
from pathlib import Path
from pathlib import PurePosixPath

RELEASES = {
    "Compression-Lab.zip": 73613213,
    "Gemma-E2B-Lab.zip": 1095840,
    "Gemma-Fixed-Pruning.zip": 672182,
    "Gemma-E2B-Refit.zip": 105998807,
    "Gemma-E2B-Fixed-Width.zip": 226000325,
    "Gemma-E2B-10pct.zip": 355351797,
    "Gemma-E2B-Stack.zip": 447686335,
}

def check(folder):
    csvout=csv.writer(sys.stdout)
    csvout.writerow(("release","member","bytes","sha256"))
    found=0
    for name,size in RELEASES.items():
        path=folder/name
        if not path.is_file():
            print("missing",name,file=sys.stderr)
            continue
        if path.stat().st_size!=size:
            raise ValueError(f'Unexpected length of {name}')
        with zipfile.ZipFile(path) as z:
            members=z.infolist()
            if sum(i.file_size for i in members)>2_000_000_000:
                raise ValueError('Unexpected expanded length')
            names=set()
            for entry in members:
                key=PurePosixPath(entry.filename)
                if key.is_absolute() or '..' in key.parts or key in names:
                    raise ValueError(f'Unexpected member {key}')
                names.add(key)
                if entry.is_dir():
                    continue
                with z.open(entry) as data:
                    h=hashlib.sha256()
                    for buf in iter(lambda:data.read(1<<20),b''):
                        h.update(buf)
                csvout.writerow((name,entry.filename,entry.file_size,h.hexdigest()))
        found+=1
        print("verified",name,file=sys.stderr)
    return found

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    n=check(args.folder)
    print(n,'of',len(RELEASES),'present',file=sys.stderr)
    sys.exit(0 if n==len(RELEASES) else 1)
