// Isolate each compressed token relative to the same BOS and compare complete distributions.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <cmath>
#include <vector>
#include <chrono>
#include <algorithm>
#include <string>
using namespace std;
constexpr int D=8960,V=262144, Q=176, R=256;
static vector<float> basis((1+R)*D), features;
static vector<unsigned char> codes(V*Q);
static vector<int> ids;
static bool replace_rows=false;
static uint64_t keep=0;
static int hits=0;
static bool callback(ggml_tensor*t,bool ask,void*){
 if(string(t->name).find("inp_per_layer_selected")!=0)return false;
 if(ask)return true;
 if(!replace_rows)return true;
 if(t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)||t->ne[0]!=D||t->ne[1]!=int64_t(ids.size()+1))abort();
 if(keep){
   vector<float> actual(features.size());
   ggml_backend_tensor_get(t,actual.data(),D*sizeof(float),actual.size()*sizeof(float));
   for(int j=0;j<(int)ids.size();++j)
    for(int layer=0;layer<35;layer++)if((keep>>layer)&1){
     size_t off=j*D+layer*R;copy_n(actual.data()+off,R,features.data()+off);
    }
 }
 ggml_backend_tensor_set(t,features.data(),D*sizeof(float),features.size()*sizeof(float));
 ++hits;return true;
}
double elapsed(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc,char**argv){
 if(argc<3)return 1;
 auto t0=elapsed();if(argc>4)keep=stoull(argv[4]);
 llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;
 mp.lazy_mode=LLAMA_LAZY_MODE_ON;mp.use_extra_bufts=false;
 auto m=llama_model_load_from_file(argv[1],mp);if(!m)return 2;
 auto v=llama_model_get_vocab(m);if(llama_vocab_n_tokens(v)!=V)return 3;
 auto decode=ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float;
 ifstream f(argv[2],ios::binary);vector<unsigned char> raw((R+1)*D/R*Q);
 if(!f.read((char*)raw.data(),raw.size())||!f.read((char*)codes.data(),codes.size()))return 4;
 decode(raw.data(),basis.data(),basis.size());
 const int bs=argc>3?stoi(argv[3]):64;
 auto cp=llama_context_default_params();cp.n_seq_max=bs;cp.kv_unified=true;cp.n_ctx=512;cp.n_batch=cp.n_ubatch=bs+1;
 cp.n_threads=cp.n_threads_batch=6;cp.cb_eval=callback;
 auto c=llama_init_from_model(m,cp);if(!c)return 5;
 auto b=llama_batch_init(bs+1,0,bs);vector<float> z0(size_t(V)*bs);
 cout<<"id,kl_nats,symmetric_kl_nats,top0,top1,teacher_prob,student_prob\n"<<setprecision(9);
 int n=0;
 for(;;){
  int i;ids.clear();
  while((int)ids.size()<bs&&cin>>i){if(i<0||i>=V)return 6;ids.push_back(i);}
  if(ids.empty())break;
  int k=ids.size();
  b.n_tokens=k+1;b.pos[0]=0;b.token[0]=llama_vocab_bos(v);b.n_seq_id[0]=k;b.logits[0]=0;
  features.resize(k*D);
  #pragma omp parallel for num_threads(5)
  for(int j=0;j<k;j++){
   b.seq_id[0][j]=j;b.pos[j+1]=1;b.token[j+1]=ids[j];b.n_seq_id[j+1]=1;b.seq_id[j+1][0]=j;b.logits[j+1]=1;
   alignas(64) float z[R];decode(codes.data()+ids[j]*Q,z,R);
   for(int d=0;d<D;d++){
    const float*w=basis.data()+D+d*R;float s=0;
    for(int h=0;h<R;h++)s+=w[h]*z[h];
    features[j*D+d]=basis[d]+s;
   }
  }
  replace_rows=false;llama_memory_clear(llama_get_memory(c),true);
  if(llama_decode(c,b))return 7;
  for(int j=0;j<k;++j){auto a=llama_get_logits_ith(c,j+1);if(!a)return 8;copy(a,a+V,z0.data()+size_t(j)*V);}
  replace_rows=true;hits=0;llama_memory_clear(llama_get_memory(c),true);
  if(llama_decode(c,b))return 9;
  auto z=llama_get_logits_ith(c,1);if(!z||hits!=1){cerr<<"callback count "<<hits<<endl;return 10;}
  for(int j=0;j<k;++j)if(llama_get_logits_ith(c,j+1)!=z+size_t(j)*V)return 12;
  vector<double> kl(k),l1(k),p(k),q(k);vector<int> top(k),other(k);
  #pragma omp parallel for num_threads(5)
  for(int j=0;j<k;j++){
   auto x=z0.data()+size_t(j)*V;auto y=z+size_t(j)*V;
   int a=max_element(x,x+V)-x,e=max_element(y,y+V)-y;
   double sx=0,sy=0,da=0,db=0;
   for(int r=0;r<V;++r){
    double u=double(x[r])-x[a],v=double(y[r])-y[e];
    double w=exp(u),t=exp(v);sx+=w;sy+=t;da+=w*(u-v);db+=t*(v-u);
   }
   kl[j]=da/sx+log(sy/sx);l1[j]=0.5*(da/sx+db/sy);top[j]=a;other[j]=e;
   p[j]=1/sx;q[j]=exp(y[a]-y[e])/sy;
  }
  for(int j=0;j<k;j++){
   if(!isfinite(kl[j])||kl[j]<-1e-7)return 11;
   cout<<ids[j]<<','<<kl[j]<<','<<l1[j]<<','<<top[j]<<','<<other[j]<<','<<p[j]<<','<<q[j]<<'\n';
  }
  cout<<flush;n+=k;if(n%512==0||n==k||k!=bs)cerr<<"Scored "<<n<<" in "<<elapsed()-t0<<" s\n";
 }
 llama_batch_free(b);llama_free(c);llama_model_free(m);llama_backend_free();
}
