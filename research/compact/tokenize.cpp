#include "llama.h"
#include <vector>
#include <string>
#include <iostream>
#include <algorithm>
#include <cstdio>
#include <cassert>
int main(int argc,char**argv) {
 if(argc!=2) return 2;
 auto mp=llama_model_default_params();mp.vocab_only=true;mp.n_gpu_layers=0;
 auto *m=llama_model_load_from_file(argv[1],mp); if(!m) return 3;
 auto *v=llama_model_get_vocab(m);
 std::vector<llama_token> ids(65536);
 std::string text,buf; char scratch[16384];
 int doc=0,fail=0;
 while(getline(std::cin,text)){
   int n=llama_tokenize(v,text.data(),text.size(),ids.data(),ids.size(),false,false);
   if(n<=0)return 4;
   buf.clear();
   for(int i=0;i<n;++i){
     int k=llama_token_to_piece(v,ids[i],scratch,sizeof(scratch),0,false);
     if(k<0)return 5;
     buf.append(scratch,k);
   }
   if(text!=buf){++fail;if(fail<4)std::cerr<<"decode differs on doc "<<doc<<"\n";}
   int count[2]={n,text==buf};
   std::cout.write(reinterpret_cast<const char*>(count),sizeof(count));
   std::cout.write(reinterpret_cast<const char*>(ids.data()),n*sizeof(llama_token));
   doc++;
 }
 std::cerr<<"docs "<<doc<<" mismatches "<<fail<<"\n";
 llama_model_free(m);return 0;
}
