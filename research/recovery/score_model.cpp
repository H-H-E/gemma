#include "model.hpp"
int main(int argc,char**argv){
 if(argc<4){cerr<<"score_model CHECKPOINT ADAPTER|- OUT [capture] < inputs.tsv\n";return 2;}
 double start=clockms();
 Adapter adapter;adapter.load(argv[2]);string tag=argv[3];
 adapter.save=argc>4&&string(argv[4])=="capture";
 if(adapter.save)adapter.capture.open(tag+".hidden",ios::binary);
 ofstream loss(tag+".loss.csv"),chat(tag+".chat.csv"),timing(tag+".time.csv");
 if(!loss||!chat||!timing||(adapter.save&&!adapter.capture))return 3;
 loss<<"doc,pos,input,target,top,nll\n"<<setprecision(10);
 chat<<"doc,prompt_tokens,generated,stopped,first_ms,decode_ms,reply_hex\n";
 llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;
 auto m=e2c::load(argv[1],mp);
 if(!m)return 4;
 auto v=llama_model_get_vocab(m);if(llama_vocab_n_tokens(v)!=VOC)return 5;
 auto cp=llama_context_default_params();
 cp.n_seq_max=16;cp.kv_unified=true;cp.n_ctx=512;cp.n_batch=cp.n_ubatch=256;cp.n_threads=cp.n_threads_batch=6;
 if(adapter.save||adapter.rank){cp.cb_eval=Adapter::cb;cp.cb_eval_user_data=&adapter;}
 auto c=llama_init_from_model(m,cp);if(!c)return 6;
 auto b=llama_batch_init(256,0,1);
 int counter=0,doc=0,g=0,positions=0;
 vector<int> ids(4096),ys(256),docs(256);int rows=0,seq=0;
 double loaded=clockms(),end_text=0;
 auto decode=[&](llama_batch batch,int expected){
  adapter.calls=0;
  if(llama_decode(c,batch))throw runtime_error("decode failed");
  llama_synchronize(c);
  if((adapter.rank||adapter.save)&&adapter.calls!=expected){
    cerr<<"Expected "<<expected<<" final representations got "<<adapter.calls<<"\n";
    throw runtime_error("missing adapter hook");
  }
 };
 auto flush=[&](){
  if(!rows)return;
  llama_memory_clear(llama_get_memory(c),true);b.n_tokens=rows;
  decode(b,rows);
  for(int j=0;j<rows;j++){
    const float*z=llama_get_logits_ith(c,j);
    int y=ys[j],top=max_element(z,z+VOC)-z;
    double sum=0;
    for(int k=0;k<VOC;k++)sum+=exp(double(z[k])-z[top]);
    double val=log(sum)+double(z[top])-z[y];if(!isfinite(val))abort();
    loss<<docs[j]<<','<<b.pos[j]<<','<<b.token[j]<<','<<y<<','<<top<<','<<val<<'\n';
  }
  positions+=rows;loss.flush();rows=seq=0;
  if(++counter%4==1)cerr<<"Positions "<<positions<<" elapsed_s "<<(clockms()-start)/1000<<"\n";
 };
 string line;
 while(getline(cin,line)){
   if(line.size()<3||line[1]!='\t')return 7;
   char mode=line[0];string s=line.substr(2);
   if(mode=='Q'){
    flush();if(!g)end_text=clockms();
    s="<|turn>user\n"+s+"<turn|>\n<|turn>model\n";
    llama_memory_clear(llama_get_memory(c),true);
    double a=clockms();
    int n=llama_tokenize(v,s.data(),s.size(),ids.data(),ids.size(),true,true);
    if(n<=0||n>256)return 8;
    decode(llama_batch_get_one(ids.data(),n),1);
    string reply;int h=0;double first=0;
    for(;h<16;h++){
      auto z=llama_get_logits_ith(c,-1);int t=max_element(z,z+VOC)-z;
      if(!h)first=clockms();
      if(llama_vocab_is_eog(v,t))break;
      char buf[16384];int k=llama_token_to_piece(v,t,buf,sizeof(buf),0,true);
      if(k<0)return 9;
      reply.append(buf,k);
      if(h+1<16)decode(llama_batch_get_one(&t,1),1);
    }
    chat<<g++<<','<<n<<','<<h<<','<<int(h<16)<<','<<first-a<<','<<clockms()-first<<','<<hexstr(reply)<<endl;
    continue;
   }
   if(g||(mode!='T'&&mode!='S'))return 10;
   if(mode=='S'){
     auto sep=s.find('\t');if(sep==string::npos)return 11;
     s="<|turn>user\n"+s.substr(0,sep)+"<turn|>\n<|turn>model\n"+s.substr(sep+1)+"<turn|>";
   }
   int n=llama_tokenize(v,s.data(),s.size(),ids.data(),ids.size(),true,mode=='S');
   if(n<2||n>257||ids[0]!=llama_vocab_bos(v))return 12;
   if(rows+n-1>256||seq>=16)flush();
   string decoded;
   for(int j=0;j<n-1;++j){
    b.token[rows]=ids[j];b.pos[rows]=j;b.n_seq_id[rows]=1;b.seq_id[rows][0]=seq;b.logits[rows]=1;
    docs[rows]=doc;ys[rows]=ids[j+1];rows++;
    char buf[16384];int k=llama_token_to_piece(v,ids[j+1],buf,sizeof(buf),0,mode=='S');
    if(k<0)return 13;
    decoded.append(buf,k);
   }
   if(decoded!=s){cerr<<"round trip failed "<<doc<<endl;return 14;}
   doc++;seq++;
 }
 flush();if(!g)end_text=clockms();
 rusage usage{};getrusage(RUSAGE_SELF,&usage);
 timing<<"docs,tokens,chats,load_ms,text_ms,total_ms,peak_kib\n"<<doc<<','<<positions<<','<<g<<','<<loaded-start<<','<<end_text-loaded<<','<<clockms()-start<<','<<usage.ru_maxrss<<endl;
 llama_batch_free(b);llama_free(c);llama_model_free(m);llama_backend_free();
}
