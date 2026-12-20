// Single-token forced choice. Input lines carry the number of labels and the
// literal prompt. Output columns a through d are unnormalized final logits.
#include "optic.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

using namespace std;
static double mcq_ms() {
    return chrono::duration<double,milli>(chrono::steady_clock::now().time_since_epoch()).count();
}
static void ensure_mcq(bool ok, const char *what) {
    if (!ok) throw runtime_error(what);
}

int main(int argc, char **argv) try {
    if (argc != 4 && !(argc == 5 && string(argv[4])=="--serial")) {
        cerr << "Usage: mcq MODEL ADAPTER|- OUT [--serial] < blinded.tsv\n";
        return 2;
    }
    const int limit = argc==5 ? 1 : 16;
    double start = mcq_ms();
    Adapter adapter;
    adapter.load(argv[2]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto *model = e2c::load(argv[1], mp);
    ensure_mcq(model != nullptr, "Cannot load model");
    auto *vocab = llama_model_get_vocab(model);
    ensure_mcq(llama_vocab_n_tokens(vocab)==262144, "Unexpected vocabulary");
    array<llama_token,4> choices;
    char scratch[16384];
    for (int k=0;k<4;k++) {
        char letter = 'A'+k;
        ensure_mcq(llama_tokenize(vocab,&letter,1,&choices[k],1,false,false)==1,
                   "Expected one token per letter");
        ensure_mcq(llama_token_to_piece(vocab,choices[k],scratch,sizeof(scratch),0,false)==1 &&
                   scratch[0]==letter, "Letter failed round trip");
    }
    auto cp = llama_context_default_params();
    cp.n_seq_max = 16;
    cp.kv_unified = true;
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 256;
    cp.n_threads = cp.n_threads_batch = 6;
    if (adapter.rank) {
        cp.cb_eval = Adapter::cb;
        cp.cb_eval_user_data = &adapter;
    }
    auto *ctx = llama_init_from_model(model,cp);
    ensure_mcq(ctx != nullptr, "Cannot create context");
    auto batch = llama_batch_init(256,0,1);
    ofstream out(string(argv[3])+".mcq.csv"), timing(string(argv[3])+".mcq.time.csv");
    ensure_mcq(out.good() && timing.good(), "Cannot open outputs");
    out << "doc,pred,a,b,c,d,n,choices,batch\n" << setprecision(10);
    int tokens=0, docs=0, batches=0;
    double loaded=mcq_ms();
    struct Question { int last, length, k; };
    vector<Question> questions;
    batch.n_tokens=0;
    auto flush = [&]() {
        if (questions.empty()) return;
        llama_memory_clear(llama_get_memory(ctx),true);
        adapter.calls=0;
        ensure_mcq(llama_decode(ctx,batch)==0,"Prefill failed");
        llama_synchronize(ctx);
        ensure_mcq(!adapter.rank || adapter.calls==batch.n_tokens, "Adapter coverage mismatch");
        for (const auto &q : questions) {
            // llama_get_logits_ith takes the original batch token index,
            // including non-output rows. Only each final input has logits.
            const float *logits = llama_get_logits_ith(ctx,q.last);
            ensure_mcq(logits != nullptr, "Missing terminal logits");
            array<float,4> scores;
            for (int i=0;i<4;i++) {
                scores[i]=logits[choices[i]];
                ensure_mcq(isfinite(scores[i]), "Non-finite score");
            }
            int winner=max_element(scores.begin(),scores.begin()+q.k)-scores.begin();
            out << docs++ << ',' << char('A'+winner);
            for (float s : scores) out << ',' << s;
            out << ',' << q.length << ',' << q.k << ',' << batches << '\n';
        }
        out.flush();
        ensure_mcq(out.good(), "Write failed");
        tokens += batch.n_tokens;
        batches++;
        batch.n_tokens=0;
        questions.clear();
    };
    string line;
    llama_token ids[256];
    while (getline(cin,line)) {
        ensure_mcq(line.size()>2 && (line[0]=='2'||line[0]=='4') && line[1]=='\t' &&
                   line.find('\t',2)==string::npos && line.find('\r')==string::npos, "Bad input");
        const string text="<|turn>user\n"+line.substr(2)+"<turn|>\n<|turn>model\n";
        int n=llama_tokenize(vocab,text.data(),text.size(),ids,256,true,true);
        ensure_mcq(n>=2 && n<=256 && ids[0]==llama_vocab_bos(vocab),"Bad prompt tokens");
        string decoded;
        for (int j=1;j<n;j++) {
            int m=llama_token_to_piece(vocab,ids[j],scratch,sizeof(scratch),0,true);
            ensure_mcq(m>=0,"Token piece too long");
            decoded.append(scratch,m);
        }
        ensure_mcq(decoded==text,"Prompt failed round trip");
        // The 16/32/40 prefixes all end on eight-question boundaries. Never
        // cross those boundaries so a longer prefix preserves earlier batches.
        if (batch.n_tokens+n>256 || int(questions.size())>=limit ||
            (!questions.empty() && (docs+questions.size())%8==0)) flush();
        for (int j=0;j<n;j++) {
            int i=batch.n_tokens++;
            batch.token[i]=ids[j];
            batch.pos[i]=j;
            batch.n_seq_id[i]=1;
            batch.seq_id[i][0]=static_cast<llama_seq_id>(questions.size());
            batch.logits[i]=j+1==n;
        }
        questions.push_back({batch.n_tokens-1,n,line[0]-'0'});
    }
    ensure_mcq(cin.eof(),"Read failed");
    flush();
    ensure_mcq(docs>0,"Empty run");
    double end=mcq_ms();
    rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    timing << "docs,tokens,batches,load_ms,prefill_ms,total_ms,peak_kib\n"
           << docs << ',' << tokens << ',' << batches << ',' << loaded-start << ','
           << end-loaded << ',' << end-start << ',' << usage.ru_maxrss << endl;
    ensure_mcq(timing.good(),"Timing write failed");
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const exception &err) {
    cerr << "MCQ: " << err.what() << '\n';
    return 1;
}
