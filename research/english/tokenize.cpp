#include "llama.h"
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>
int main(int argc,char**argv) {
    if (argc!=2) return 1;
    auto params=llama_model_default_params();
    params.vocab_only=true;
    params.n_gpu_layers=0;
    auto *model=llama_model_load_from_file(argv[1],params);
    if (!model) return 2;
    auto *v=llama_model_get_vocab(model);
    if (llama_vocab_n_tokens(v)!=262144) return 3;
    std::vector<llama_token> ids(8192), wrapped(8192);
    std::string s;
    while (std::getline(std::cin,s)) {
        int n=llama_tokenize(v,s.data(),s.size(),ids.data(),ids.size(),false,false);
        int m=llama_tokenize(v,s.data(),s.size(),wrapped.data(),wrapped.size(),true,true);
        if (n<=0 || m!=n+1 || wrapped[0]!=llama_vocab_bos(v) ||
            !std::equal(ids.begin(),ids.begin()+n,wrapped.begin()+1)) return 4;
        for (int j=0;j<n;++j) std::cout<<ids[j]<<' ';
        std::cout<<'\n';
    }
    llama_model_free(model);
    return std::cout?0:5;
}
