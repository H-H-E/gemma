#include "e2c.hpp"
#include <fstream>
#include <iostream>
using namespace e2c;
int main(int argc,char**argv)try{
 if(argc==4&&string(argv[1])=="verify"){Image(argv[2]).verify(argv[3]);return 0;}
 if(argc!=5||string(argv[1])!="pack")return 2;
 FD src(open(argv[2],O_RDONLY|O_CLOEXEC));
 FD dst(open(argv[3],O_RDWR|O_CREAT|O_EXCL|O_CLOEXEC,0644));
 double t0=now();Header h{};memcpy(h.magic,"E2BCPU01",8);h.size=src.len();
 ifstream in(argv[4]);check(bool(in>>h.begin>>h.end)&&h.end>h.begin&&h.end<h.size,"Malformed span");
 dst.copy(src,page,0,h.end);
 u64 p=page+h.end,d=h.end;
 int type;u64 row,count;
 vector<B> buf(chunk);
 while(in>>type>>row>>count){
  check(row==d&&d+count<=h.size,"Bad tensor interval");
  while(count){
   auto n=min(count,chunk);src.rw(buf.data(),d,n,false);
   int tag=compact::supports(type)?type:255;vector<B> data;
   if(tag==255)data.assign(buf.begin(),buf.begin()+n);else data=compact::encode(type,buf.data(),n);
   Block b{u32(tag),u32(n),u32(data.size())};
   dst.rw(&b,p,sizeof(b),true);p+=sizeof(b);dst.rw(data.data(),p,data.size(),true);
   p+=data.size();d+=n;count-=n;h.frames++;
  }
 }
 check(d==h.size,"Uncovered bytes");dst.rw(&h,0,sizeof(h),true);
 cout<<"source "<<h.size<<" encoded "<<p<<" frames "<<h.frames<<" saved "<<h.size-p<<" elapsed "<<now()-t0<<endl;
 return 0;
}catch(const exception&e){cerr<<e.what()<<endl;return 1;}
