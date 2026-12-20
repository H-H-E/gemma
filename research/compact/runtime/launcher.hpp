#pragma once
#include "llama.h"
#include "e2c.hpp"
extern "C" int e2c_map_view(int image,int source,uint64_t start,uint64_t stop);
namespace e2c {
static llama_model *load(const char *path,llama_model_params params){
 params.lazy_mode=LLAMA_LAZY_MODE_ON;params.use_extra_bufts=false;
 double a=now();
 auto action=[&]()->llama_model*{
  char magic[8];{FD f(open(path,O_RDONLY|O_CLOEXEC));f.rw(magic,0,8,false);}
  if(!memcmp(magic,"GGUF",4))return llama_model_load_from_file(path,params);
  Image view(path);
  auto h=view.h;
  check(sysconf(_SC_PAGESIZE)==page,"Expected Linux 4K pages");
  u64 left=(h.begin+page-1)&~(page-1),right=h.end&~(page-1);
  FD shared(memfd_create("e2b_densetensors",MFD_CLOEXEC));
  check(!ftruncate(shared.fd,h.size),"Cannot reserve model view");
  shared.copy(view.src,0,page,left);
  shared.copy(view.src,right,page+right,h.end-right);
  view.decode(shared);
  double b=now();
  struct stat usage{};check(!fstat(shared.fd,&usage),"memfd stat failed");
  check(!e2c_map_view(shared.fd,view.src.fd,left,right),"Cannot register mapped table");
  const auto fpath=string("/proc/self/fd/")+to_string(shared.fd);
  auto model=llama_model_load_from_file(fpath.c_str(),params);
  int mapped=e2c_map_view(-1,-1,0,0);
  fprintf(stderr,"mapping direct_bytes=%llu memfd_allocated=%llu mappings=%d decode_ms=%.4f\n",(unsigned long long)(right-left),(unsigned long long)usage.st_blocks*512,mapped,1e3*(b-a));
  if(!model||mapped!=1){if(model)llama_model_free(model);throw runtime_error("Mapped load failed");}
  return model;
 };
 try{auto m=action();fprintf(stderr,"load_ms %.4f\n",1e3*(now()-a));return m;}
 catch(const exception &e){fprintf(stderr,"Model loading failed: %s\n",e.what());return nullptr;}
}
}
