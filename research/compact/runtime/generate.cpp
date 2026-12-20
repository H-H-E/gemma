#include "launcher.hpp"
#include "guard.hpp"
// Single-prompt CLI or one independent request per line. Linux CPU, deterministic, text only.
#include "llama.h"
#include <chrono>
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>
using namespace std;
int main(int argc,char**argv){
 if(argc<2){cerr<<"generate MODEL [limit] [--lines]\n";return 2;}
 Guard guard(argv[1]);
 const int limit=argc>2?stoi(argv[2]):96;
 if(limit<1||limit>2048)return 2;
 const bool batch=argc>3&&string(argv[3])=="--lines";
 llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;
 auto m=e2c::load(argv[1],mp);if(!m)return 3;
 auto v=llama_model_get_vocab(m);const int V=llama_vocab_n_tokens(v);
 auto cp=llama_context_default_params();cp.n_ctx=4096;cp.n_batch=512;cp.n_ubatch=128;cp.n_threads=cp.n_threads_batch=6;
 auto c=llama_init_from_model(m,cp);if(!c)return 4;
 string question;vector<int> ids(4096);
 if(batch)cout<<"id,prompt,outputs,finished,hex,trace\n";
 for(int line=0;;line++){
  if(batch){if(!getline(cin,question))break;}
  else{if(line>0)break;question=string(istreambuf_iterator<char>(cin),{});}
  while(!question.empty()&&(question.back()=='\n'||question.back()=='\r'))question.pop_back();
  string s="<|turn>user\n"+question+"<turn|>\n<|turn>model\n";
  int n=llama_tokenize(v,s.data(),s.size(),ids.data(),ids.size(),true,true);
  if(n<=0||n+limit>4096){cerr<<"Prompt too long\n";return 5;}
  if(!guard.accepts(ids.data(),n)){cerr<<"Input needs an omitted row. Use the full model.\n";return 41;}
  llama_memory_clear(llama_get_memory(c),true);
  for(int j=0;j<n;j+=512){auto b=llama_batch_get_one(ids.data()+j,min(n-j,512));if(llama_decode(c,b))return 6;}
  int last=ids[n-1],h=0;string reply,ts;
  for(;h<limit;h++){
   auto logits=llama_get_logits_ith(c,-1);
   int t=max_element(logits,logits+V)-logits;
   ts+=to_string(last)+" ";
   if(llama_vocab_is_eog(v,t))break;
   char text[8192];int z=llama_token_to_piece(v,t,text,sizeof(text),0,true);if(z<0)return 7;
   if(batch)reply.append(text,z);else{cout.write(text,z);cout.flush();}
   last=t;
   if(h+1<limit&&!guard.allows(t)){cerr<<"Continuation needs an omitted row. Use the full model.\n";return 42;}
   if(h+1<limit&&llama_decode(c,llama_batch_get_one(&last,1)))return 8;
  }
  if(batch){
   cout<<line<<","<<n<<","<<h<<","<<int(h<limit)<<",";
   for(unsigned char ch:reply)printf("%02x",ch);
   cout<<","<<ts<<endl;
  }else cout<<endl;
 }
 llama_free(c);llama_model_free(m);llama_backend_free();
}
