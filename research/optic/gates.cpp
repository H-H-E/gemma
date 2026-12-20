// Frozen post-GELU gates in semantic token order for all Gemma 4 E2B layers.
#include "model.hpp"
struct Capture {
 ofstream data{"work/gates.f32",ios::binary}, ids{"work/ids.i32",ios::binary};
 vector<float> buffer;
 int count=0, n=0;
 static bool cb(ggml_tensor*t,bool ask,void* arg){
  if(t->op!=GGML_OP_UNARY||ggml_get_unary_op(t)!=GGML_UNARY_OP_GELU||t->ne[0]!=256)return false;
  if(ask)return true;
  auto &a=*(Capture*)arg;
  if(!ggml_is_contiguous(t)||t->type!=GGML_TYPE_F32||ggml_nelements(t)!=256*a.n||a.count>=35) abort();
  ggml_backend_tensor_get(t,a.buffer.data()+a.count++*a.n*256,0,a.n*256*sizeof(float));
  return true;
 }
};
int main(int argc,char**argv){
 if(argc!=2)return 1;
 double start=clockms();llama_backend_init();
 auto mp=llama_model_default_params();mp.n_gpu_layers=0;
 auto m=e2c::load(argv[1],mp);if(!m)return 2;
 auto v=llama_model_get_vocab(m);
 auto cp=llama_context_default_params(); Capture cap;
 cp.n_ctx=512;cp.n_batch=cp.n_ubatch=256;cp.n_seq_max=16;cp.kv_unified=true;cp.n_threads=cp.n_threads_batch=6;
 cp.cb_eval=Capture::cb;cp.cb_eval_user_data=&cap;
 auto c=llama_init_from_model(m,cp);if(!c)return 3;
 auto b=llama_batch_init(256,0,1);
 int rows=0,seq=0,npos=0;
 auto flush=[&](){
  if(!rows)return;
  cap.count=0;cap.n=b.n_tokens=rows;cap.buffer.resize(35*256*rows);
  llama_memory_clear(llama_get_memory(c),true);
  if(llama_decode(c,b))abort();
  llama_synchronize(c);
  if(cap.count!=35){cerr<<"captured "<<cap.count<<" gates"<<endl;abort();}
  for(int i=0;i<rows;i++)
   for(int j=0;j<35;j++)cap.data.write((char*)(cap.buffer.data()+(j*rows+i)*256),256*sizeof(float));
  cap.ids.write((char*)b.token,rows*4);
  if(!cap.data||!cap.ids)abort();
  npos+=rows;rows=seq=0;
  cerr<<"Captured "<<npos<<" tokens at "<<(clockms()-start)*.001<<" s"<<endl;
 };
 string line;int ids[1024];
 while(getline(cin,line)){
  if(line.size()<3||line[1]!='\t')return 4;
  string s=line.substr(2);bool chat=line[0]=='S';
  if(chat){
   auto k=s.find('\t');if(k==string::npos)return 5;
   s="<|turn>user\n"+s.substr(0,k)+"<turn|>\n<|turn>model\n"+s.substr(k+1)+"<turn|>";
  }
  int n=llama_tokenize(v,s.data(),s.size(),ids,1024,true,chat)-1;
  if(n<=0||n>256)return 6;
  if(rows+n>256||seq>=16)flush();
  for(int i=0;i<n;i++){
   b.token[rows]=ids[i];b.pos[rows]=i;b.n_seq_id[rows]=1;b.seq_id[rows][0]=seq;b.logits[rows++]=1;
  }
  seq++;
 }
 flush();
 llama_batch_free(b);llama_free(c);llama_model_free(m);llama_backend_free();
}
