#pragma once
#include "../optic.hpp"
// Compact full-row exceptions. Decode by the same Adapter::row and hook as
// OPLE0002, with zeros only at code positions the full-row branch never reads.
struct CompactAdapter : Adapter {
 void load(string path){
  if(path=="-")return;
  ifstream f(path,ios::binary);
  auto get=[&](void*p,size_t n){if(!f.read((char*)p,n))throw runtime_error("Short tiered row pack");};
  char magic[8];uint32_t h[6];get(magic,8);get(h,24);
  if(memcmp(magic,"OPLE0003",8)){f.close();Adapter::load(path);return;}
  if(h[0]!=VOC||h[1]!=H||h[2]!=170||h[3]!=4||h[4]>VOC||h[5]>110411)throw runtime_error("Invalid tiered header");
  rank=680;groups=170;
  auto readq=[&](vector<float>& v,size_t n){
   vector<uint8_t> buf(n/256*176);get(buf.data(),buf.size());
   v.resize(n);ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float(buf.data(),v.data(),n);
   for(float x:v)if(!isfinite(x))throw runtime_error("Nonfinite decoder");
  };
  readq(means,H);readq(basis,H*rank);readq(books,groups*1024);
  directory.resize(VOC);int prev=-1;
  for(unsigned i=0;i<h[4];i++){
   int j;get(&j,4);if(j<=prev||j>=VOC)throw runtime_error("Exception index");
   directory[j]={(1ull<<35)-1,int(i*35)};prev=j;
  }
  codes.resize(size_t(VOC)*groups);
  for(int i=0;i<VOC;i++)if(!directory[i].mask)get(codes.data()+i*groups,136);
  vector<int> top(h[5]);get(top.data(),top.size()*4);prev=-1;
  for(int j:top){
   if(j<=prev||j>=VOC||directory[j].mask)throw runtime_error("High-rate index");
   get(codes.data()+j*groups+136,34);prev=j;
  }
  data.resize(size_t(h[4])*6160);get(data.data(),data.size());
  if(f.peek()!=EOF)throw runtime_error("Trailing bytes");
 }
};
