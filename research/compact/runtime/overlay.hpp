#pragma once
#include <cstdint>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>
// This Linux-only hook runs solely for an explicitly registered file, in its caller's thread.
namespace e2cmap {
struct Region {dev_t dev{};ino_t ino{};int fd=-1;uint64_t start=0,stop=0;int mapped=0,image=-1;void *base=nullptr;uint64_t released=0;};
static thread_local Region current;
static void map_table(int image,void *base,uint64_t size){
 auto &r=current;
 if(r.fd<0)return;
 struct stat s{};
 if(fstat(image,&s)!=0 || s.st_dev!=r.dev || s.st_ino!=r.ino)return;
 if(r.start>=r.stop||r.stop>size||sysconf(_SC_PAGESIZE)!=4096||r.start%4096||r.stop%4096)throw std::runtime_error("Invalid mapped span");
 // Replace only interior pages of the just-created anonymous image mapping.
 void *at=(uint8_t*)base+r.start;
 if(mmap(at,r.stop-r.start,PROT_READ,MAP_SHARED|MAP_FIXED,r.fd,4096+r.start)!=at)throw std::runtime_error("Cannot map lookup pages");
 r.base=base;++r.mapped;
}
}
extern "C" __attribute__((visibility("default"))) int e2c_map_view(int image,int source,uint64_t start,uint64_t stop);
extern "C" int e2c_map_view(int image,int source,uint64_t start,uint64_t stop){
 auto &r=e2cmap::current;
 if(image<0){int n=r.mapped;fprintf(stderr,"released_bytes %llu\n",(unsigned long long)r.released);r={};return n;}
 struct stat st{},src{};
 if(r.fd>=0||fstat(image,&st)||fstat(source,&src)||start>=stop||start%4096||stop%4096||stop>(uint64_t)st.st_size||stop+4096>(uint64_t)src.st_size)return -1;
 r.image=image;r.dev=st.st_dev;r.ino=st.st_ino;r.fd=source;r.start=start;r.stop=stop;r.mapped=0;return 0;
}
#include <fcntl.h>
#include <linux/falloc.h>
extern "C" void e2c_recycle(void*,uint64_t,uint64_t);
extern "C" void e2c_recycle(void* mapping,uint64_t off,uint64_t bytes){
 auto &r=e2cmap::current;
 if(r.fd<0||r.image<0||r.base!=mapping||off<r.stop)return;
 // Only complete interior pages of a synchronous CPU copy may be discarded.
 const uint64_t begin=(off+4095)&~uint64_t(4095),end=(off+bytes)&~uint64_t(4095);
 if(end>begin && fallocate(r.image,FALLOC_FL_KEEP_SIZE|FALLOC_FL_PUNCH_HOLE,begin,end-begin)==0)r.released+=end-begin;
}
