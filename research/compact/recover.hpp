#pragma once
// CPU-only gather for partial Q5_K rows. The main model and its tokens are unchanged.
#include "ggml.h"
#include "gguf.h"
#include <stdexcept>
#include <cstring>
#include <vector>
#include <cmath>
#include <string>
namespace ple_prefix {
static constexpr const char *key="gemma4.ple_prefix.v1";
static constexpr const char *basis="gemma4.ple_basis.v1";
using Storage=std::vector<std::string>;
struct Entry {uint32_t offset,count;};
static_assert(sizeof(Entry)==8);
static constexpr uint32_t vocab=262144;
static Entry lookup(const Storage &store, unsigned t){
    GGML_ASSERT(t<vocab);
    Entry e;
    std::memcpy(&e,store[0].data()+8*t,8);
    return e;
}
static const char *array(gguf_context *ctx,const char *name,size_t n){
    int i=gguf_find_key(ctx,name);
    if(i<0 || gguf_get_kv_type(ctx,i)!=GGUF_TYPE_ARRAY ||
       gguf_get_arr_type(ctx,i)!=GGUF_TYPE_UINT8 || gguf_get_arr_n(ctx,i)!=n)
        throw std::runtime_error("Unexpected compact Gemma directory");
    return (const char*)gguf_get_arr_data(ctx,i);
}
static Storage load(gguf_context *ctx,int64_t blocks){
    Storage s;
    s.emplace_back(array(ctx,key,8*vocab),8*vocab);
    bool pca=gguf_find_key(ctx,basis)>=0;
    uint64_t off=0;
    for(unsigned t=0;t<vocab;t++){
        auto e=lookup(s,t);
        if(e.offset!=off||e.count>35||(t==0 && e.count!=35))
            throw std::runtime_error("Bad PLE block");
        off+=e.count+(pca&&e.count<35);
    }
    if((int64_t)(off+off%2)!=blocks)throw std::runtime_error("Invalid PLE span");
    if(pca){
        constexpr int n=8960*257;
        auto src=array(ctx,basis,(n/256)*176);
        std::vector<float> out(n);
        ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float(src,out.data(),n);
        for(float f:out)if(!std::isfinite(f))throw std::runtime_error("Nonfinite basis");
        s.emplace_back(reinterpret_cast<const char*>(out.data()),n*sizeof(float));
    }
    return s;
}
static void reconstruct(ggml_tensor*dst,int ith,int nth,void*user){
    const Storage &s=*static_cast<const Storage*>(user);
    const auto ple=dst->src[0],ids=dst->src[1];
    GGML_ASSERT(ple->type==GGML_TYPE_Q5_K && ids->type==GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(ple)&&ggml_is_contiguous(ids)&&ggml_is_contiguous(dst));
    auto decode=ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float;
    for(int j=ith;j<dst->ne[1];j+=nth){
        auto e=lookup(s,((const int32_t*)ids->data)[j]);
        const uint8_t *src=(const uint8_t*)ple->data+size_t(e.offset)*176;
        float *out=(float*)dst->data+j*8960;
        int len=e.count*256;
        if(len)decode(src,out,len);
        if(len==8960)continue;
        if(s.size()==1){std::fill(out+len,out+8960,0.0f);continue;}
        alignas(64) float code[256];
        decode(src+e.count*176,code,256);
        const float *mu=(const float*)s[1].data();
        for(int i=len;i<8960;i++){
            const float *w=mu+8960+i*256;
            float sum=0;
            for(int k=0;k<256;k++)sum+=code[k]*w[k];
            out[i]=sum+mu[i];
        }
    }
}
static ggml_tensor *gather(ggml_context *ctx,ggml_tensor *ple,ggml_tensor *ids,const Storage &s){
    ggml_tensor *src[]={ple,ids};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,8960,ids->ne[0],1,1,src,2,reconstruct,GGML_N_TASKS_MAX,const_cast<Storage*>(&s));
}
}
