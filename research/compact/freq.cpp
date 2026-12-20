#include <cstdlib>
#include "llama.h"
#include <string>
#include <vector>
#include <iostream>
#include <fstream>
#include <cmath>
#include <algorithm>
using namespace std;
int main(int argc,char** argv){
 if(argc<2)return 1;
 llama_backend_init();auto p=llama_model_default_params();p.vocab_only=true;p.n_gpu_layers=0;
 auto m=llama_model_load_from_file((std::string(std::getenv("BASE"))+"/Q4_0.gguf").c_str(),p);if(!m)return 2;
 auto v=llama_model_get_vocab(m);int V=llama_vocab_n_tokens(v);vector<double> counts(V);
 string s;vector<int> toks(3072);size_t entries=0;
 bool ids=string(argv[1])=="ids";
 while(getline(cin,s)){
  double w=1;
  if(!ids){auto i=s.find('\t');if(i==string::npos)abort();w=stod(s.substr(0,i));s=s.substr(i+1);}
  auto len=llama_tokenize(v,s.data(),s.size(),toks.data(),toks.size(),ids,ids);
  if(len<0)abort();
  for(int j=0;j<len;j++){if(ids){if(j)cout<<' ';cout<<toks[j];}else counts[toks[j]]+=w;}
  if(ids)cout<<'\n';entries++;
 }
 if(!ids){ofstream out(argv[1],ios::binary);out.write((char*)counts.data(),8*V);}
 cerr<<"processed "<<entries<<"\n";llama_model_free(m);llama_backend_free();
}
