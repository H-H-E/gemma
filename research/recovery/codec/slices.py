"""Compare transport encoders on a deterministic composite of local slices.
Usage: python slices.py pu_12_0.e2c pu_12_0.layout Q4_0.gguf meta.json ./repack ./distribute
This is a codec test. The composite is not a model.
"""
import hashlib, json, pathlib, struct, subprocess, sys, tempfile
P=pathlib.Path
def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def main(arc,layout,original,meta,packer,base):
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        root=P(tmp)
        src,desc,out,old,restored=[root/x for x in ("composite","layout","arc","e2c","out")]
        lo,hi=map(int,P(layout).read_text().splitlines()[0].split())
        assert 0<lo<=48_000_000 and hi>=lo+176*232000
        def append(f,start,n):
            f.seek(start)
            while n:
                b=f.read(min(n,1<<20))
                assert b
                sink.write(b)
                n-=len(b)
        with src.open("wb") as sink, desc.open("w") as d:
            with P(arc).open("rb") as f:
                assert f.read(8)==b"E2BCPU01"
                append(f,4096,lo)
                append(f,4096+lo+176*200000,176*32000)
                print(lo,sink.tell(),file=d)
            views=json.loads(P(meta).read_text())["tensors"]
            with P(original).open("rb") as f:
                for t,stride in [(12,144),(2,18),(3,20),(0,4)]:
                    _,start,length=next(v[-3:] for v in views.values() if v[2]==t and v[-1]>=1500000)
                    n=min(length,4_000_000)//stride*stride
                    print(t,sink.tell(),n,file=d)
                    append(f,start,n)
        subprocess.run([base,"pack",src,old,desc],check=True)
        baseline=old.stat().st_size
        with old.open("rb") as f:
            _,_,_,end,frames=struct.unpack("<8s4Q",f.read(40))
            f.seek(4096+end)
            for _ in range(frames):
                kind,n,z=struct.unpack("<3I",f.read(12))
                print("E2C frame",kind,n,z+12)
                f.seek(z,1)
        old.unlink()
        subprocess.run([packer,"pack",src,out,desc],check=True)
        subprocess.run([packer,"verify",out,src],check=True)
        subprocess.run([packer,"unpack",out,restored],check=True)
        subprocess.run(["cmp",src,restored],check=True)
        print("raw",src.stat().st_size,"E2C",baseline,"new",out.stat().st_size)
        print("source",digest(src),"unpack",digest(restored))
        restored.unlink()
        with out.open("r+b") as f:
            f.seek(-100,2)
            x=f.read(1)
            f.seek(-1,1)
            f.write(bytes([x[0]^1]))
        r=subprocess.run([packer,"unpack",out,restored],capture_output=True)
        assert r.returncode==1 and not restored.exists()
        print("damaged frame rejected")
if __name__=="__main__":
    main(*sys.argv[1:])
