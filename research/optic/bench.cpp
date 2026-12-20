// Fixed trajectory, batch-one prefill plus twelve single-token steps.
#include "optic.hpp"
int main(int argc,char**argv){
 if(argc!=4)return 1;
 double start=clockms();Adapter adapter;adapter.load(argv[2]);
 llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;
 auto m=e2c::load(argv[1],mp);if(!m)return 2;
 auto v=llama_model_get_vocab(m);
 auto cp=llama_context_default_params();
 cp.n_seq_max=1;cp.kv_unified=true;cp.n_ctx=512;cp.n_batch=cp.n_ubatch=256;
 cp.n_threads=cp.n_threads_batch=6;
 if(adapter.rank){cp.cb_eval=Adapter::cb;cp.cb_eval_user_data=&adapter;}
 auto c=llama_init_from_model(m,cp);if(!c)return 3;
 double load=clockms()-start;
 auto decode=[&](int *x,int n){
  adapter.calls=0;
  if(llama_decode(c,llama_batch_get_one(x,n)))throw runtime_error("Decode failed");
  llama_synchronize(c);if(adapter.rank&&adapter.calls!=n)abort();
  const float*z=llama_get_logits_ith(c,-1);
  return int(max_element(z,z+VOC)-z);
 };
 string text;
 int doc=0,a[256],b[256];
 while(getline(cin,text)){
  auto i=text.find('\t');if(i==string::npos)return 4;
  string q="<|turn>user\n"+text.substr(0,i)+"<turn|>\n<|turn>model\n",s=text.substr(i+1);
  llama_memory_clear(llama_get_memory(c),true);
  auto pre=clockms();
  int n=llama_tokenize(v,q.data(),q.size(),a,256,true,true);if(n<1||n>256)return 5;
  int first=decode(a,n);
  double ttft=clockms()-pre;
  int k=llama_tokenize(v,s.data(),s.size(),b,256,false,false);if(k<12)return 6;
  int checksum=0;
  auto d=clockms();
  for(int j=0;j<12;j++)checksum^=decode(b+j,1);
  double dt=clockms()-d;
  rusage r{};getrusage(RUSAGE_SELF,&r);
  cout<<argv[3]<<','<<doc++<<','<<n<<','<<load<<','<<ttft<<",12,"<<dt<<','<<12000/dt<<','<<r.ru_maxrss<<','<<first<<','<<checksum<<endl;
 }
 if(doc!=4)return 7;
 llama_free(c);llama_model_free(m);llama_backend_free();
}
