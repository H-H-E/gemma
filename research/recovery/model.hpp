#pragma once
#include "llama.h"
#include "ggml-backend.h"
#include "launcher.hpp"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <string>
#include <cmath>
#include <iomanip>
#include <chrono>
#include <sys/resource.h>
using namespace std;
constexpr int D=1536,VOC=262144;
static double clockms(){return chrono::duration<double,milli>(chrono::steady_clock::now().time_since_epoch()).count();}
static string hexstr(const string&s){
 static const char *hex="0123456789abcdef";
 string out;
 for(unsigned char c:s){out+=hex[c>>4];out+=hex[c&15];}return out;
}
struct Adapter{
 // A and B are tied-projection residual factors, stored in the LM head's Q4_K format.
 int rank=0;vector<float> ab;float strength=0;
 vector<float> scratch;
 ofstream capture;bool save=false;
 int calls=0,expected=0;
 void load(string path){
  if(path=="-")return;
  ifstream in(path,ios::binary);char magic[8];
  if(!in.read(magic,8)||memcmp(magic,"PLORA001",8)||!in.read((char*)&rank,4)||!in.read((char*)&strength,4)||rank<1||rank>128||!isfinite(strength))throw runtime_error("Invalid adapter header");
  vector<uint8_t> raw(size_t(2*rank)*864);
  if(!in.read((char*)raw.data(),raw.size())||in.peek()!=EOF)throw runtime_error("Invalid adapter size");
  ab.resize(2*rank*D);
  ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(raw.data(),ab.data(),ab.size());
  for(float v:ab)if(!isfinite(v))throw runtime_error("Invalid weight");
 }
 static bool cb(ggml_tensor *t,bool ask,void*arg){
  Adapter& a=*(Adapter*)arg;
  if(string(t->name)!="result_norm")return false;
  if(ask)return true;
  auto n=ggml_nelements(t);
  if(t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)||t->ne[0]!=D||n%D!=0)abort();
  a.scratch.resize(n);
  ggml_backend_tensor_get(t,a.scratch.data(),0,n*sizeof(float));
  if(a.save)a.capture.write((char*)a.scratch.data(),n*sizeof(float));
  if(a.rank){
   for(int64_t i=0;i<n;i+=D){
    float*h=a.scratch.data()+i;
    alignas(64) float low[128];
    for(int r=0;r<a.rank;r++){
     const float*x=a.ab.data()+r*D;
     float sum=0;
     #pragma omp simd reduction(+:sum)
     for(int k=0;k<D;k++)sum+=h[k]*x[k];
     low[r]=sum*a.strength;
    }
    for(int r=0;r<a.rank;r++){
     const float*y=a.ab.data()+(r+a.rank)*D;
     #pragma omp simd
     for(int k=0;k<D;k++)h[k]+=low[r]*y[k];
    }
   }
   ggml_backend_tensor_set(t,a.scratch.data(),0,n*sizeof(float));
  }
  a.calls+=n/D;
  return true;
 }
};
