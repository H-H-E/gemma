// A targeted rank-four head update. Four token IDs encode a fixed one-hot output factor.
// Only the first answer position gets a correction. No keyword/answer lookups or prompt routing.
#include "model.hpp"
#include <array>
#include <set>
int main(int argc,char** argv){
 if(argc!=4){cerr<<"special MODEL FILE|- OUTPUT < prompts\n";return 2;}
 bool adapt=string(argv[2])!="-";
 llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;
 auto m=e2c::load(argv[1],mp);if(!m)return 3;
 auto v=llama_model_get_vocab(m);if(llama_vocab_n_tokens(v)!=VOC)return 4;
 int keys[4];int j=0;
 for(string x:{"one","two","three","four"}){
   if(llama_tokenize(v,x.data(),x.size(),keys+j,1,false,false)!=1)throw runtime_error("label must be a single token");j++;
 }
 vector<float> ab(4*D);
 if(adapt){
   ifstream in(argv[2],ios::binary);char hdr[8];int k[4];vector<unsigned char>w(4*864);
   if(!in.read(hdr,8)||memcmp(hdr,"SYLRANK4",8)||!in.read((char*)k,16)||memcmp(keys,k,16)||!in.read((char*)w.data(),w.size())||in.peek()!=EOF)throw runtime_error("bad adapter");
   ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(w.data(),ab.data(),ab.size());
   for(float f:ab)if(!isfinite(f))throw runtime_error("nonfinite weight");
 }
 Adapter a;auto cp=llama_context_default_params();
 cp.n_ctx=512;cp.n_batch=cp.n_ubatch=256;cp.n_threads=cp.n_threads_batch=3;
 cp.cb_eval=Adapter::cb;cp.cb_eval_user_data=&a;
 auto c=llama_init_from_model(m,cp);if(!c)return 5;
 string path=argv[3];
 ofstream out(path+".csv");ofstream hidd(path+".hidden",ios::binary);
 if(!out||!hidd)return 6;
 out<<"doc,n,t0,t1,t2,t3,z0,z1,z2,z3,other,top,steps,stopped,reply_hex\n"<<setprecision(10);
 string line;int nrow=0;int ids[256];
 double start=clockms();
 while(getline(cin,line)){
   string s="<|turn>user\n"+line+"<turn|>\n<|turn>model\n";
   llama_memory_clear(llama_get_memory(c),true);
   int n=llama_tokenize(v,s.data(),s.size(),ids,256,true,true);
   if(n<=0||n>256)return 7;
   a.calls=0;
   if(llama_decode(c,llama_batch_get_one(ids,n))||a.calls!=1)return 8;
   hidd.write((char*)a.scratch.data(),D*sizeof(float));
   string response;int step=0;
   for(;step<16;++step){
      const float* raw=llama_get_logits_ith(c,-1);
      int t;
      if(step==0){
         vector<float> z(raw,raw+VOC);
         float other=-INFINITY;
         for(int k=0;k<VOC;k++)if(k!=keys[0]&&k!=keys[1]&&k!=keys[2]&&k!=keys[3])other=max(other,z[k]);
         out<<nrow<<','<<n;for(int k:keys)out<<','<<k;
         for(int r=0;r<4;++r){
           int k=keys[r];double delta=0;
           if(adapt){
             for(int i=0;i<D;i++)delta+=double(ab[r*D+i])*a.scratch[i];
             // Gemma 4 E2B softcap = 30. Recover raw logit, add learned delta, and recap.
             double b=clamp(double(raw[k])/30.,-.99999999,.99999999);
             z[k]=30.*tanh(atanh(b)+delta/30.);
           }
           out<<','<<z[k];
         }
         t=max_element(z.begin(),z.end())-z.begin();out<<','<<other<<','<<t;
      }else t=max_element(raw,raw+VOC)-raw;
      if(llama_vocab_is_eog(v,t))break;
      char buf[16384];int len=llama_token_to_piece(v,t,buf,sizeof(buf),0,true);if(len<0)return 9;
      response.append(buf,len);
      if(step+1<16&&llama_decode(c,llama_batch_get_one(&t,1)))return 10;
   }
   out<<','<<step<<','<<int(step<16)<<','<<hexstr(response)<<endl;nrow++;
 }
 cerr<<"queries "<<nrow<<" seconds "<<(clockms()-start)/1000<<endl;
 llama_free(c);llama_model_free(m);llama_backend_free();
}
