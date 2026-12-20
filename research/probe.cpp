// Linux CPU ablation driver. Reconstructed from the experiment's capture and chat programs.
#include "llama.h"
#include "ggml-backend.h"
#ifdef USE_E2M
#include "mapped/launcher.hpp"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

constexpr int L=35;
struct Arm {string name;array<vector<int>,L> mask;};
static array<int,L> hits;
static Arm *current;
static ofstream fit_out;
static int nt;
static bool fit;
static int width(int i){return i<15?6144:12288;}
static void require_ok(bool ok,const char *s){if(!ok)throw runtime_error(s);}

static bool hook(ggml_tensor *t,bool ask,void *){
    const string name(t->name);
    if(name.find("ffn_geglu-")!=0)return false;
    if(ask)return true;
    int i=stoi(name.substr(10));
    if(i<0 || i>=L || t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
       t->ne[0]!=width(i) || t->ne[1]!=nt || t->ne[2]!=1 || t->ne[3]!=1)abort();
    ++hits[i];
    if(!fit && current->mask[i].empty() && current->name!="write")return true;
    int d=width(i);
    vector<float> a(d*nt);
    ggml_backend_tensor_get(t,a.data(),0,a.size()*sizeof(float));
    if(fit){
        vector<float> e(d,0.f);
        for(int p=1;p<nt;p++){
            float *x=a.data()+d*p;
            double sq=0;
            for(int j=0;j<d;j++)sq+=double(x[j])*x[j];
            if(!(sq>0 && isfinite(sq)))abort();
            double scale=double(d)/(sq*(nt-1));
            for(int j=0;j<d;j++)e[j]+=x[j]*x[j]*scale;
        }
        int dims[]={i,d};
        fit_out.write((char*)dims,8);
        fit_out.write((char*)e.data(),sizeof(float)*d);
    }else{
        for(int p=0;p<nt;p++)for(int j:current->mask[i])a[p*d+j]=0;
        ggml_backend_tensor_set(t,a.data(),0,a.size()*sizeof(float));
    }
    return true;
}

int main(int argc,char **argv)try{
    require_ok(argc==5,"usage: probe model fit|eval|chat masks output_prefix");
    string mode=argv[2],dest=argv[4],s;
    fit=mode=="fit";
    bool chat=mode=="chat";
    require_ok(fit||chat||mode=="eval","mode");
    vector<Arm> arms(1);
    arms.front().name="reference";
    if(fit){
        fit_out.open(dest+".f32",ios::binary);
        require_ok(bool(fit_out),"output");
    }else{
        ifstream f(argv[3]);
        while(getline(f,s)){
            istringstream in(s);
            Arm arm;
            require_ok(bool(in>>arm.name) && arm.name!="reference","arm");
            for(int l,j;in>>l;){
                require_ok(bool(in>>j) && l>=0 && l<L && j>=0 && j<width(l),"coordinate");
                arm.mask[l].push_back(j);
            }
            require_ok(in.eof(),"malformed line");
            for(auto &q:arm.mask){
                sort(q.begin(),q.end());
                require_ok(adjacent_find(q.begin(),q.end())==q.end(),"duplicate");
            }
            arms.push_back(arm);
        }
        require_ok(arms.size()>1,"missing masks");
    }
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
#ifdef USE_E2M
    auto *model=e2c::load(argv[1],mp);
#else
    auto *model=llama_model_load_from_file(argv[1],mp);
#endif
    require_ok(model,"model");
    auto *v=llama_model_get_vocab(model);
    int V=llama_vocab_n_tokens(v);
    require_ok(V==262144,"vocabulary");
    auto cp=llama_context_default_params();
    cp.n_ctx=256;
    cp.n_batch=cp.n_ubatch=128;
    cp.n_threads=cp.n_threads_batch=6;
    cp.cb_eval=hook;
    auto *c=llama_init_from_model(model,cp);
    require_ok(c,"context");
    auto b=llama_batch_init(128,0,1);
    ofstream ids_out(dest+".ids"),obs(dest+".csv");
    require_ok(bool(ids_out)&&bool(obs),"output");
    obs<<setprecision(12);
    if(chat)obs<<"doc,trial,finished,hex\n";
    else obs<<"doc,trial,pos,input,target,top,ref_top,nll,ref_nll,kl\n";
    int doc=0;
    while(getline(cin,s)){
        if(chat)s="<|turn>user\n"+s+"<turn|>\n<|turn>model\n";
        vector<llama_token> ids(4096);
        int len=llama_tokenize(v,s.data(),int(s.size()),ids.data(),int(ids.size()),true,true);
        require_ok(len>=4 && ids[0]==2 && (!chat||len<=128),"tokenization");
        int n=chat?len:min(len-1,fit?25:17);
        ids_out<<doc;
        for(int i=0;i<n+int(!chat);i++)ids_out<<" "<<ids[i];
        ids_out<<'\n';
        vector<float> base((fit||chat)?0:V*n);
        vector<double> loss(n);
        vector<int> best(n);
        for(size_t k=0;k<arms.size();++k){
            current=&arms[k];
            llama_memory_clear(llama_get_memory(c),true);
            auto decode=[&](const llama_token *tok,int count,int offset){
                nt=count;
                b.n_tokens=nt;
                hits.fill(0);
                for(int p=0;p<nt;p++){
                    b.token[p]=tok[p];b.pos[p]=offset+p;
                    b.n_seq_id[p]=1;b.seq_id[p][0]=0;b.logits[p]=1;
                }
                require_ok(llama_decode(c,b)==0,"decode");
                llama_synchronize(c);
                for(auto h:hits)require_ok(h==1,"one callback per layer");
            };
            decode(ids.data(),n,0);
            if(fit){fit_out.flush();require_ok(bool(fit_out),"energy write");continue;}
            if(chat){
                string reply;
                bool done=false;
                for(int step=0;step<12;step++){
                    float *z=llama_get_logits_ith(c,-1);
                    llama_token t=int(max_element(z,z+V)-z);
                    if(llama_vocab_is_eog(v,t)){done=true;break;}
                    char text[8192];
                    int m=llama_token_to_piece(v,t,text,8192,0,true);
                    require_ok(m>=0,"piece");
                    reply.append(text,m);
                    if(step<11)decode(&t,1,n+step);
                }
                obs<<doc<<','<<current->name<<','<<done<<',';
                const char *hex="0123456789abcdef";
                for(unsigned char ch:reply)obs<<hex[ch>>4]<<hex[ch&15];
                obs<<'\n';
                continue;
            }
            for(int p=0;p<n;p++){
                float *z=llama_get_logits_ith(c,p),*a=base.data()+p*V;
                if(!k)copy_n(z,V,a);
                if(current->name=="write"||current->name=="sham")
                    require_ok(!memcmp(a,z,V*sizeof(float)),"control mismatch");
                int top=int(max_element(z,z+V)-z),y=ids[p+1];
                if(!k)best[p]=top;
                double u=0,r=0,kl=0;
                for(int j=0;j<V;j++){
                    u+=exp(double(z[j])-z[top]);
                    if(k){
                        double w=exp(double(a[j])-a[best[p]]);
                        r+=w;
                        kl+=w*(double(a[j])-z[j]);
                    }
                }
                double lse=log(u)+z[top],nll=lse-z[y];
                if(!k)loss[p]=nll;
                if(k)kl=kl/r+lse-log(r)-a[best[p]];
                require_ok(isfinite(nll)&&isfinite(kl)&&kl>=-1e-8,"scores");
                obs<<doc<<','<<current->name<<','<<p<<','<<ids[p]<<','<<y<<','
                   <<top<<','<<best[p]<<','<<nll<<','<<loss[p]<<','<<kl<<'\n';
            }
        }
        obs.flush();require_ok(bool(obs),"result write");
        ++doc;
    }
    llama_batch_free(b);
    llama_free(c);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}catch(const exception &e){cerr<<e.what()<<endl;return 2;}
