"""Compare transport sizes for an original GGUF and one adaptive E2C image."""
import hashlib, json, os, pathlib, shutil, struct, subprocess, sys, tempfile, time
P=pathlib.Path
HERE=P(__file__).resolve().parent
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def check_space(path,minimum=0):
    subprocess.run(['df','-h',path],check=True)
    if shutil.disk_usage(path).free<minimum+250_000_000:
        raise RuntimeError('Insufficient free space')
def baseline_layout(meta,layout):
    tensors=json.loads(meta.read_text())['tensors']
    _,_,kind,start,length=tensors['per_layer_token_embd.weight']
    if kind!=13:
        raise ValueError('Expected Q5_K PLE')
    with layout.open('x') as f:
        end=start+length
        print(start,end,file=f)
        for _,_,t,offset,n in sorted(tensors.values(),key=lambda row:row[-2]):
            if offset>=end:
                print(t,offset,n,file=f)
def measure(root,src,layout):
    arc=root/'transport.arc'
    exe=root/'repack'
    print('Packing',src.name,flush=True)
    start=time.perf_counter()
    result=subprocess.run([exe,'pack',src,arc,layout],stderr=subprocess.PIPE,text=True,check=True)
    pack=time.perf_counter()-start
    check_space(root)
    n,compressed=src.stat().st_size,arc.stat().st_size
    groups={}
    for row in result.stderr.splitlines():
        t,size,z=map(int,row.split())
        entry=groups.setdefault(str(t),dict(raw=0,archive=0))
        entry['raw']+=size
        entry['archive']+=z
    if sum(v['raw'] for v in groups.values())!=n or sum(v['archive'] for v in groups.values())+12!=compressed:
        raise ValueError('Incorrect byte totals')
    print('Verifying',n,'bytes against',compressed,'archive bytes',flush=True)
    start=time.perf_counter()
    subprocess.run([exe,'verify',arc,src],check=True)
    verify=time.perf_counter()-start
    values=dict(gguf_bytes=n,archive_bytes=compressed,saved_bytes=n-compressed,
                saved_pct=100*(1-compressed/n),gguf_sha256=digest(src),
                archive_sha256=digest(arc),verified_all_bytes=True,
                pack_wall_seconds=round(pack,3),verify_wall_seconds=round(verify,3),
                by_type=groups,global_overhead_bytes=12)
    arc.unlink()
    check_space(root)
    return values
def main(original,metadata,adaptive,layout,output):
    if output.exists():
        raise FileExistsError(output)
    work=HERE.parent/'work'
    work.mkdir(exist_ok=True)
    with adaptive.open('rb') as f:
        signature,n,lo,hi,frames=struct.unpack('<8s4Q',f.read(40))
    if signature!=b'E2BCPU01' or [lo,hi]!=list(map(int,layout.read_text().splitlines()[0].split())):
        raise ValueError('Input files disagree about PLE boundaries')
    worst=max(original.stat().st_size,2*n)+5_000_000
    if worst>=3_500_000_000:
        raise ValueError('Temporary disk use may exceed budget')
    with tempfile.TemporaryDirectory(prefix='archive-test-',dir=work) as tmp:
        root=P(tmp)
        os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR=tmp)
        check_space(root,original.stat().st_size+5_000_000)
        for code,target in [('pack.cpp','repack'),('decode_e2c.cpp','decode_e2c')]:
            subprocess.run(['g++','-O3','-march=native','-std=c++17',HERE/code,'-lzstd','-o',root/target],check=True)
        baseline_layout(metadata,root/'base.layout')
        a=measure(root,original,root/'base.layout')
        check_space(root,2*n+5_000_000)
        gguf=root/'adaptive.gguf'
        subprocess.run([root/'decode_e2c',adaptive,gguf],check=True)
        check_space(root,n+5_000_000)
        b=measure(root,gguf,layout)
        b.update(e2c_bytes=adaptive.stat().st_size,e2c_sha256=digest(adaptive),verified_e2c_to_gguf=True)
        gguf.unlink()
        check_space(root)
    summary=dict(gguf_vs_gguf_saved_pct=100*(1-b['gguf_bytes']/a['gguf_bytes']),
                 archive_vs_archive_saved_pct=100*(1-b['archive_bytes']/a['archive_bytes']),
                 adaptive_archive_vs_original_gguf_saved_pct=100*(1-b['archive_bytes']/a['gguf_bytes']),
                 adaptive_archive_vs_e2c_saved_pct=100*(1-b['archive_bytes']/b['e2c_bytes']),
                 adaptive_archive_vs_e2c_saved_bytes=b['e2c_bytes']-b['archive_bytes'])
    out={'method':'GGRARC1','threads':1,'scope':'Storage only. Restore GGUF before inference. Model files only, excluding runtime and any adapters.',
         'original':a,'adaptive':b,'summary':summary}
    with output.open('x') as f:
        json.dump(out,f,indent=2)
        f.write('\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    main(*(P(p).resolve() for p in sys.argv[1:]))
