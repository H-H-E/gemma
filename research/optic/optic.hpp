#pragma once
#include "llama.h"
#include "ggml-backend.h"
#include "launcher.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <fstream>
#include <cmath>
#include <iomanip>
#include <sys/resource.h>
using namespace std;
constexpr int VOC=262144, H=8960, GR=140, R=560, L=35;
static double clockms(){return chrono::duration<double,milli>(chrono::steady_clock::now().time_since_epoch()).count();}
static string hexstr(const string&s){
 static const char *digits="0123456789abcdef";string z;
 for(unsigned char c:s){z+=digits[c>>4];z+=digits[c&15];}return z;
}
struct Adapter{
 int rank=0,calls=0,groups=GR;
 vector<float> means,basis,books,rows;
 vector<int> ids;
 vector<uint8_t> codes,data;
 struct Entry {uint64_t mask=0;int off=0;};
 vector<Entry> directory;
 void load(string path){
  if(path=="-")return;
  ifstream in(path,ios::binary);
  auto get=[&](void*p,size_t n){if(!in.read((char*)p,n))throw runtime_error("Short OPLE file");};
  char magic[8];uint32_t h[6];get(magic,8);get(h,24);
  bool tier=!memcmp(magic,"OPLE0002",8);groups=tier?170:GR;
  if((!tier&&memcmp(magic,"OPLE0001",8))||h[0]!=VOC||h[1]!=H||h[2]!=unsigned(groups)||h[3]!=4||h[4]>VOC||h[5]>VOC*35)throw runtime_error("Invalid OPLE header");
  auto unpack=[&](vector<float>& v,size_t n){
   vector<uint8_t> a(n/256*176);get(a.data(),a.size());v.resize(n);
   ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float(a.data(),v.data(),n);
   for(float f:v)if(!isfinite(f))throw runtime_error("Nonfinite OPLE weight");
  };
  unpack(means,H);unpack(basis,H*groups*4);unpack(books,groups*256*4);
  codes.resize(size_t(VOC)*groups);
  if(tier){
    for(int j=0;j<VOC;j++)get(codes.data()+j*groups,136);
    vector<uint32_t> top(110411);get(top.data(),top.size()*4);
    int prev=-1;
    for(uint32_t j:top){
     if(j>=VOC||int(j)<=prev)throw runtime_error("Tier index out of order");
     get(codes.data()+j*groups+136,34);prev=j;
    }
  }else get(codes.data(),codes.size());
  directory.resize(VOC);uint32_t blocks=0,prev=0;
  for(unsigned i=0;i<h[4];i++){
    uint32_t id;uint64_t mask;get(&id,4);get(&mask,8);
    if(id>=VOC||(i&&id<=prev)||!mask||(mask>>L))throw runtime_error("Bad OPLE directory");
    prev=id;directory[id]={mask,int(blocks)};blocks+=__builtin_popcountll(mask);
  }
  if(h[5]!=blocks)throw runtime_error("OPLE block count mismatch");
  data.resize(size_t(blocks)*176);get(data.data(),data.size());
  if(in.peek()!=EOF)throw runtime_error("Trailing OPLE bytes");
  rank=4*groups;
 }
 void row(int id,float* dst)const{
  if(id<0||id>=VOC)abort();
  auto e=directory[id];
  auto dequant=ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float;
  if(e.mask==((1ull<<L)-1)){dequant(data.data()+e.off*176,dst,H);return;}
  alignas(64) float z[680];
  for(int g=0;g<groups;g++)memcpy(z+4*g,&books[(g*256+codes[id*groups+g])*4],16);
  // Keep the accumulator in cache. Decoder is contiguous in output coordinates.
  for(int p=0;p<H;p+=1280){
   float*out=dst+p;copy_n(means.data()+p,1280,out);
   for(int k=0;k<rank;k++){
    const float*b=basis.data()+k*H+p;
    #pragma omp simd
    for(int j=0;j<1280;j++)out[j]+=z[k]*b[j];
   }
  }
  for(int l=0;l<L;++l)if(e.mask&(1ull<<l))dequant(data.data()+176*e.off++,dst+256*l,256);
 }
 static bool cb(ggml_tensor*t,bool ask,void*arg){
  if(strncmp(t->name,"inp_per_layer_selected",22)!=0)return false;
  if(ask)return true;
  Adapter&a=*(Adapter*)arg;
  ggml_tensor* tok=t->src[1];
  int n=t->ne[1];
  if(!tok||tok->type!=GGML_TYPE_I32||!ggml_is_contiguous(tok)||ggml_nelements(tok)!=n||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)||t->ne[0]!=H||ggml_nelements(t)!=H*n)abort();
  a.ids.resize(n);a.rows.resize(n*H);
  ggml_backend_tensor_get(tok,a.ids.data(),0,n*4);
  #pragma omp parallel for if(n>=8) schedule(dynamic,4)
  for(int j=0;j<n;j++)a.row(a.ids[j],a.rows.data()+j*H);
  ggml_backend_tensor_set(t,a.rows.data(),0,n*H*4);
  a.calls+=n;return true;
 }
};
