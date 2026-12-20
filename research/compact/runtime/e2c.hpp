#pragma once
// The file contains a directly mapped Q5_K table and losslessly encoded tensor frames.
// Linux little endian, x86-64, 4 KiB memory pages.
#include "codec.hpp"
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <vector>
#include <string>
#include <memory>
#include <stdexcept>
#include <atomic>
namespace e2c {
using namespace std;
using u64=uint64_t;using u32=uint32_t;using B=uint8_t;
constexpr u64 page=4096,limit=3041378400ULL,chunk=4194288;
static_assert(chunk%144==0);
struct Header{char magic[8];u64 size,begin,end,frames;};
struct Block{u32 type,n,r;};
static_assert(sizeof(Header)==40&&sizeof(Block)==12);
static void check(bool test,const char *msg){if(!test)throw runtime_error(msg);}
static double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
struct FD {
 int fd;
 explicit FD(int fd):fd(fd){check(fd>=0,"Cannot open model file");}
 FD(const FD&)=delete;~FD(){if(fd>=0)close(fd);}
 u64 len()const{struct stat s{};check(fstat(fd,&s)==0,"Cannot stat model");return s.st_size;}
 void rw(void *dst,u64 pos,size_t size,bool write)const{
  auto p=(B*)dst;
  while(size>0){
   ssize_t r=write?pwrite(fd,p,size,pos):pread(fd,p,size,pos);
   if(r<0&&errno==EINTR)continue;
   check(r>0,"File read or write failed");
   p+=r;pos+=r;size-=r;
  }
 }
 void copy(const FD&src,u64 offset,u64 origin,u64 bytes,bool compare=false)const{
  vector<B> v(chunk),w(compare?chunk:0);
  while(bytes){auto n=min(bytes,chunk);src.rw(v.data(),origin,n,false);
   if(compare){rw(w.data(),offset,n,false);check(!memcmp(v.data(),w.data(),n),"Uncoded data mismatch");}
   else rw(v.data(),offset,n,true);
   bytes-=n;offset+=n;origin+=n;}
 }
};
struct Job{Block h;u64 pos,dst;};
struct Image{
 FD src;
 Header h{};
 vector<Job> jobs;
 explicit Image(const char *file):src(open(file,O_RDONLY|O_CLOEXEC)){
  src.rw(&h,0,sizeof(h),false);
  check(!memcmp(h.magic,"E2BCPU01",8)&&h.size<=limit&&h.begin>=4096&&h.end>h.begin+8192&&h.end<h.size&&h.frames>0&&h.frames<5000,"Bad header");
  u64 p=page+h.end,d=h.end;
  check(src.len()<=limit+1e6,"File outside size bound");
  for(u64 i=0;i<h.frames;i++){
   Block b{};src.rw(&b,p,sizeof(b),false);p+=sizeof(b);
   check(b.n>0&&b.n<=chunk&&b.r>0&&b.r<=b.n+25&&d+b.n<=h.size,"Frame outside size bounds");
   check((b.type==255&&b.n==b.r)||compact::supports(b.type),"Bad frame type");
   jobs.push_back({b,p,d});p+=b.r;d+=b.n;
  }
  check(p==src.len()&&d==h.size,"Missing or extra model data");
 }
 void decode(const FD&out,bool compare=false)const{
  atomic<bool> fail{false};
  #pragma omp parallel num_threads(5)
  {
   vector<B> data(chunk+25),dst(chunk),ref(compare?chunk:0);
   #pragma omp for schedule(dynamic)
   for(int i=0;i<int(jobs.size());i++){
    if(fail)continue;
    try{
     auto j=jobs[i];auto b=j.h;src.rw(data.data(),j.pos,b.r,false);
     const auto buf=b.type==255?data.data():dst.data();
     if(b.type!=255)compact::decode(b.type,data.data(),b.r,dst.data(),b.n);
     if(compare){out.rw(ref.data(),j.dst,b.n,false);check(!memcmp(ref.data(),buf,b.n),"Mismatch");}
     else out.rw(buf,j.dst,b.n,true);
    }catch(...){fail=true;}
   }
  }
  check(!fail,"Failed decoding or comparing frames");
 }
 void verify(const char*gguf)const{
  FD file(open(gguf,O_RDONLY|O_CLOEXEC));check(file.len()==h.size,"Wrong number of bytes");
  file.copy(src,0,page,h.end,true);decode(file,true);
  printf("Exact match for all %llu decoded bytes in %zu frames and direct region\n",(unsigned long long)h.size,jobs.size());
 }
};
}
