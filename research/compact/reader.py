"""Build a sibling libllama with a compact PLE gather. Never edit upstream sources."""
from pathlib import Path
import os,re,shlex,subprocess
root=Path.cwd()
out=root/'work'/'reader'
out.mkdir(parents=True,exist_ok=True)
base=Path(os.environ['BASE']).resolve()
build=base/'build'
file=base/'llama/src/models/gemma4.cpp'
s=file.read_text()

def edit(old,new):
    global s
    assert s.count(old)==1,old
    s=s.replace(old,new)

edit('void llama_model_gemma4::load_arch_tensors(llama_model_loader &)',
     'void llama_model_gemma4::load_arch_tensors(llama_model_loader & pl)')
edit('        per_layer_tok_embd   = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),    {n_embd_per_layer * n_layer, n_vocab}, TENSOR_READ_LAZY);',r'''
        auto hdr = pl.get_tensor_meta("per_layer_token_embd.weight");
        const char *key = "gemma4.ple_index.v1";
        int id = gguf_find_key(pl.metadata,key);
        if (id >= 0) {
            if (!hdr || n_vocab!=262144 || n_embd_per_layer!=256 || n_layer!=35 ||
                hdr->ne[0]!=8960 || hdr->type!=GGML_TYPE_Q5_K || hdr->ne[1]<2 ||
                hdr->ne[1]>n_vocab || gguf_get_kv_type(pl.metadata,id)!=GGUF_TYPE_ARRAY ||
                gguf_get_arr_type(pl.metadata,id)!=GGUF_TYPE_UINT8 ||
                gguf_get_arr_n(pl.metadata,id)!=size_t(n_vocab)*4)
                throw std::runtime_error("Invalid Gemma 4 E2B PLE directory");
            const auto map = (const char *)gguf_get_arr_data(pl.metadata,id);
            for (uint32_t i=0;i<n_vocab;i++) {
                uint32_t row;
                std::memcpy(&row,map+i*4,4);
                if(row>=hdr->ne[1] || (!i && row!=0))
                    throw std::runtime_error("Invalid indexed PLE row");
            }
            gguf_kv_arr[key]={std::string(map,n_vocab*4)};
            per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"), {8960,hdr->ne[1]}, TENSOR_READ_LAZY);
        } else {
            per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"), {n_embd_per_layer*n_layer,n_vocab}, TENSOR_READ_LAZY);
        }''')
edit('''            if (prefetch) {
                llama_prefetch_rows(ple, ubatch->token, ubatch->n_tokens);
            }
            ggml_backend_tensor_set(tokens, ubatch->token, 0, ubatch->n_tokens * ggml_element_size(tokens));''',r'''
            const auto it=model.gguf_kv_arr.find("gemma4.ple_index.v1");
            auto ids=ubatch->token;
            std::vector<int32_t> local;
            if (it!=model.gguf_kv_arr.end()) {
                const auto &map=it->second.at(0);
                local.resize(ubatch->n_tokens);
                for (uint32_t i=0;i<ubatch->n_tokens;i++) {
                    if(uint32_t(ids[i])>=262144)throw std::runtime_error("Bad input token");
                    std::memcpy(&local[i],map.data()+4*ids[i],4);
                }
                ids=local.data();
            }
            if (prefetch) llama_prefetch_rows(ple, ids, ubatch->n_tokens);
            ggml_backend_tensor_set(tokens, ids, 0, ubatch->n_tokens * ggml_element_size(tokens));''')
# Alternative layout. Compiled into the same reader without changing regular inference.
edit('        if (id >= 0) {', '''        if (gguf_find_key(pl.metadata,ple_prefix::key)>=0) {
            if(id>=0||!hdr||n_vocab!=262144||n_embd_per_layer!=256||n_layer!=35||
                hdr->ne[0]!=256||hdr->type!=GGML_TYPE_Q5_K)
                throw std::runtime_error("Unexpected PLE tensor");
            gguf_kv_arr[ple_prefix::key]=ple_prefix::load(pl.metadata,hdr->ne[1]);
            per_layer_tok_embd=create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"), {256,hdr->ne[1]}, TENSOR_READ_LAZY);
        } else if (id >= 0) {''')
edit('const bool prefetch = model.can_prefetch.count(ple);',
     'const bool prefetch = ple->ne[0]!=256 && model.can_prefetch.count(ple);')
for var in ('tokens','token0'):
    a='ggml_get_rows(ctx0, model.per_layer_tok_embd, inp->'+var+');'
    b='model.per_layer_tok_embd->ne[0]==256 ? ple_prefix::gather(ctx0,model.per_layer_tok_embd,inp->'+var+',model.gguf_kv_arr.at(ple_prefix::key)) : '+a
    edit(a,b)
s='#include "'+str(root/'recover.hpp')+'"\n'+s
(out/'indexed.cpp').write_text('#include <cstring>\n'+s)
commands=subprocess.check_output(['ninja','-t','commands','llama'],cwd=build,text=True).splitlines()
u=next(p for p in build.glob('src/CMakeFiles/llama.dir/Unity/*.cxx') if '/models/gemma4.cpp"' in p.read_text())
(out/'unity.cpp').write_text(re.sub(r'"[^"]*/models/gemma4.cpp"','"'+str(out/'indexed.cpp')+'"',u.read_text()))
obj=str(u.relative_to(build))+'.o'
cc=next(c for c in commands if ' -c ' in c and obj in c)
flags=shlex.split(cc.split(' -MD ')[0])
subprocess.run(flags+['-I'+str(file.parent),'-o',str(out/'indexed.o'),'-c',str(out/'unity.cpp')],cwd=build,check=True)
link=next(c for c in commands if ' -shared ' in c and obj in c)
args=[s for s in shlex.split(link.split('&&')[1]) if not s.startswith('-Wl,--dependency-file=')]
# Load the optional lossless distribution container by directly mapping its PLE.
src=base/'llama/src/llama-mmap.cpp'
mm=src.read_text()
anchor='        // page-aligned madvise over [beg, end), clamped to the file'
assert mm.count(anchor)==1
mm=mm.replace(anchor,'        e2cmap::map_table(fd,addr,file->size());\n'+anchor)
mm=mm.replace('#include "llama-mmap.h"','#include "llama-mmap.h"\n#include <stdexcept>\n#include "overlay.hpp"')
(out/'mapped.cpp').write_text(mm)
mobj='src/CMakeFiles/llama.dir/llama-mmap.cpp.o'
mcc=next(c for c in commands if ' -c ' in c and mobj in c)
mflags=shlex.split(mcc.split(' -MD ')[0])
subprocess.run(mflags+['-I'+str(src.parent),'-I'+str(root/'runtime'),'-o',str(out/'mapped.o'),'-c',str(out/'mapped.cpp')],cwd=build,check=True)
args[args.index(mobj)]=str(out/'mapped.o')
args[args.index(obj)]=str(out/'indexed.o')
args[args.index('-o')+1]=str(out/'pending.so.1')
subprocess.run(args,cwd=build,check=True)

(out/'pending.so.1').replace(out/'libllama.so.1')
