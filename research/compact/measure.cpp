#include "llama.h"
#include "runtime/guard.hpp"
#ifdef E2C
#include "launcher.hpp"
#endif
#include <chrono>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <sys/resource.h>
using namespace std;
double ms(){return chrono::duration<double,milli>(chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc,char**argv){
 if(argc!=3){cerr<<"measure MODEL OUTPUT_PREFIX\n";return 2;}
 Guard guard(argv[1]);
 double begin=ms();
 string dest=argv[2];
 llama_backend_init();
 auto mp=llama_model_default_params();
 mp.n_gpu_layers=0;mp.lazy_mode=LLAMA_LAZY_MODE_ON;mp.use_extra_bufts=false;
#ifdef E2C
 auto m=e2c::load(argv[1],mp);
#else
 auto m=llama_model_load_from_file(argv[1],mp);
#endif
 if(!m)return 3;
 auto v=llama_model_get_vocab(m);const int V=llama_vocab_n_tokens(v);
 auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=cp.n_ubatch=256;cp.n_threads=cp.n_threads_batch=6;
 auto c=llama_init_from_model(m,cp);if(!c)return 4;
 double loaded=ms();
 vector<int> ids(4096);
 auto b=llama_batch_init(256,0,1);
 ofstream logp(dest+".loss.csv"),chat(dest+".chat.csv"),timing(dest+".time.csv");
 if(!logp||!chat||!timing)return 9;
 logp<<"doc,pos,id,top,nll\n"<<setprecision(10);
 vector<double> mass(V,0.0);
 vector<double> tmp(V);
 ifstream docs("work/text.txt"),questions("work/prompts.txt");
 if(!docs||!questions)return 10;
 string s;int d=0;
 while(getline(docs,s)){
  int n=llama_tokenize(v,s.data(),s.size(),ids.data(),ids.size(),true,false);
  if(n<2||n>257||ids[0]!=llama_vocab_bos(v))return 5;
  llama_memory_clear(llama_get_memory(c),true);
  b.n_tokens=n-1;
  string recovered;
  for(int j=0;j<n-1;++j){
   b.token[j]=ids[j];b.pos[j]=j;b.n_seq_id[j]=1;b.seq_id[j][0]=0;b.logits[j]=1;
   char buf[8192];int k=llama_token_to_piece(v,ids[j+1],buf,sizeof(buf),0,false);
   if(k<0)return 11;
   recovered.append(buf,k);
  }
  if(recovered!=s){cerr<<"roundtrip mismatch "<<d<<"\n";return 12;}
  if(!guard.accepts(ids.data(),n-1))return 41;
  if(llama_decode(c,b))return 6;
  for(int j=0;j<n-1;++j){
   auto z=llama_get_logits_ith(c,j);
   int y=ids[j+1],top=max_element(z,z+V)-z;
   double sum=0;
   for(int i=0;i<V;++i)sum+=(tmp[i]=exp(double(z[i])-z[top]));
   for(int i=0;i<V;++i)mass[i]+=tmp[i]/sum;
   double nll=log(sum)+double(z[top])-z[y];
   if(!isfinite(nll))return 13;
   logp<<d<<","<<j<<","<<y<<","<<top<<","<<nll<<"\n";
  }
  ++d;logp.flush();
  if(d%12==0)cerr<<"texts "<<d<<" elapsed_ms "<<ms()-begin<<"\n";
 }
 if(d!=88)return 14;
 ofstream massout(dest+".mass.f64",ios::binary);
 massout.write((char*)mass.data(),mass.size()*sizeof(double));massout.close();
 llama_batch_free(b);
 chat<<"doc,prompt,outputs,finished,hex,ttft_ms\n";
 timing<<"run,prompt,ttft_ms,steps,decode_ms,tok_s\n";
 double text_end=ms();
 for(int line=-3;line<24;line++){
  bool fixed=line<0;
  string question="What are the main causes of the seasons on Earth? Explain your answer in detail.";
  if(!fixed&&!getline(questions,question))return 15;
  s="<|turn>user\n"+question+"<turn|>\n<|turn>model\n";
  llama_memory_clear(llama_get_memory(c),true);
  double a=ms();
  int n=llama_tokenize(v,s.data(),s.size(),ids.data(),ids.size(),true,true);
  if(n<=0||n>256)return 5;
  if(!guard.accepts(ids.data(),n))return 42;
  if(llama_decode(c,llama_batch_get_one(ids.data(),n)))return 6;
  bool refused=false;double first=0;int h=0;
  string reply;const int limit=fixed?32:16;
  for(;h<limit;h++){
   auto logits=llama_get_logits_ith(c,-1);
   int t=max_element(logits,logits+V)-logits;
   if(!h)first=ms();
   if(!fixed&&llama_vocab_is_eog(v,t))break;
   char buf[8192];int k=llama_token_to_piece(v,t,buf,sizeof(buf),0,true);
   if(k<0)return 7;
   reply.append(buf,k);
   if(h+1<limit&&!guard.allows(t)){
    fprintf(stderr,"out-of-bank id %d at request %d after %d outputs\n",t,line,h+1);
    refused=true;++h;break;
   }
   if(h+1<limit&&llama_decode(c,llama_batch_get_one(&t,1)))return 8;
  }
  double last=ms();
  if(fixed){
   if(refused){timing<<line+3<<","<<n<<","<<first-a<<",0,0,0"<<endl;continue;}
   timing<<line+3<<","<<n<<","<<first-a<<",31,"<<last-first<<","<<31000/(last-first)<<endl;
  }else{
   chat<<line<<","<<n<<","<<h<<","<<int(!refused && h<limit)<<",";
   static const char *hex="0123456789abcdef";
   for(unsigned char ch:reply)chat<<hex[ch>>4]<<hex[ch&15];
   chat<<","<<first-a<<endl;
  }
 }
 rusage usage{};getrusage(RUSAGE_SELF,&usage);
 ofstream(dest+".run.csv")<<"vocab,load_ms,loss_ms,wall_ms,maxrss_KiB\n"
     <<V<<","<<loaded-begin<<","<<text_end-loaded<<","<<ms()-begin<<","<<usage.ru_maxrss<<"\n";
 llama_free(c);llama_model_free(m);llama_backend_free();
}
