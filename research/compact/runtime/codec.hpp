#pragma once
// Lossless, self-contained chunks of GGUF tensor data. All integers are little endian.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <array>
#include <vector>
#include <algorithm>
#include <stdexcept>
#if defined(__SSE4_2__) && defined(__x86_64__)
#include <nmmintrin.h>
#endif
namespace compact {
inline bool supports(int t) { return t==0 || t==2 || t==12; }
namespace coding {
using byte=std::uint8_t;
using u32=std::uint32_t;
using u64=std::uint64_t;
using Bytes=std::vector<byte>;
constexpr u32 bits=12, total=1u<<bits, lower=1u<<23;
constexpr size_t max_size=16u<<20;
inline void require(bool b) {if (!b) throw std::runtime_error("Malformed compact tensor frame");}
inline void put16(Bytes &o,u32 a) {o.push_back(byte(a));o.push_back(byte(a>>8));}
inline void put32(Bytes &o,u32 a) {put16(o,a);put16(o,a>>16);}
inline u32 get32(const byte *b) {return u32(b[0])|(u32(b[1])<<8)|(u32(b[2])<<16)|(u32(b[3])<<24);}
struct Cursor {
    const byte *p;size_t left;
    const byte *take(size_t n) {require(n<=left);auto r=p;p+=n;left-=n;return r;}
    u32 u16(){auto b=take(2);return b[0]+(u32(b[1])<<8);}
    u32 u32le(){return get32(take(4));}
};
inline u32 crc(const byte *p,size_t n) {
    u32 c=~u32(0);
#if defined(__SSE4_2__) && defined(__x86_64__)
    while(n>=8){u64 z;std::memcpy(&z,p,8);c=u32(_mm_crc32_u64(c,z));p+=8;n-=8;}
    while(n--){c=_mm_crc32_u8(c,*p++);}
#else
    constexpr auto table=[](){
        std::array<u32,256> t{};
        for(u32 i=0;i<256;i++){u32 a=i;for(int j=0;j<8;j++)a=(a>>1)^((a&1)?0x82f63b78u:0);t[i]=a;}
        return t;
    }();
    while(n--)c=(c>>8)^table[(c^*p++)&255u];
#endif
    return ~c;
}
// Plane widths in bytes in the original record. The final zero ends the list.
inline const size_t *planes(int t) {
    static constexpr size_t f32[]={1,1,1,1,0}, q40[]={1,1,16,0}, q4k[]={1,1,1,1,4,4,4,128,0};
    return t==0?f32:t==2?q40:q4k;
}
inline size_t stride(int t){return t==0?4:t==2?18:144;}
struct Stat {u32 freq,base,limit;};
inline void plane_encode(Bytes &out,const byte *x,size_t n) {
    auto raw=[&](){out.push_back(0);out.insert(out.end(),x,x+n);};
    if(n<2){raw();return;}
    u32 cnt[256]={};
    for(size_t i=0;i<n;i++)cnt[x[i]]++;
    if(cnt[x[0]]==n){out.push_back(1);out.push_back(x[0]);return;}
    if(n<=4+512+16){raw();return;}
    // Round to the nearest representable frequencies, forcing nonzero probabilities.
    Stat m[256];u32 sum=0;
    for(int i=0;i<256;i++) {
        u32 f=cnt[i]?std::max<u32>(1,u32((u64(cnt[i])*total+n/2)/n)):0;
        m[i].freq=f;sum+=f;
    }
    while(sum!=total) {
        const bool add=sum<total;int k=-1;std::int64_t best=0;
        for(int i=0;i<256;i++) {
            if(m[i].freq<=(add?0u:1u))continue;
            std::int64_t gap=std::int64_t(cnt[i])*total-std::int64_t(n)*m[i].freq;
            if(!add)gap=-gap;
            if(k<0 || gap*std::int64_t(m[k].freq)>best*std::int64_t(m[i].freq)){best=gap;k=i;}
        }
        require(k>=0);
        if(add){m[k].freq++;sum++;}else{m[k].freq--;sum--;}
    }
    u32 base=0;bool uniform=true;
    for(auto &s:m) {
        if(s.freq!=total/256)uniform=false;
        s.base=base;s.limit=((lower>>bits)<<8)*s.freq;base+=s.freq;
    }
    if(uniform){raw();return;}
    // Interleave four independent byte-rANS states. A plane can always fall back to raw.
    Bytes scratch(n);auto p=scratch.data()+n;
    u32 state[4]={lower,lower,lower,lower};
    for(size_t i=n;i--;) {
        const Stat &s=m[x[i]];u32 v=state[i&3];
        while(v>=s.limit) {
            if(p==scratch.data()){raw();return;}
            *--p=byte(v);v>>=8;
        }
        state[i&3]=((v/s.freq)<<bits)+v%s.freq+s.base;
    }
    size_t len=size_t(scratch.data()+n-p);
    if(len+4+512+16>=n){raw();return;}
    out.push_back(2);put32(out,u32(len));
    for(const auto &s:m)put16(out,s.freq);
    for(auto v:state)put32(out,v);
    out.insert(out.end(),p,p+len);
}
struct Dec {std::uint16_t freq,base;byte symbol;};
inline void plane_decode(Cursor &in,byte *dst,size_t n) {
    const auto mode=*in.take(1);
    if(mode==0){std::memcpy(dst,in.take(n),n);return;}
    if(mode==1){std::memset(dst,*in.take(1),n);return;}
    require(mode==2);
    size_t len=in.u32le();require(len+4+512+16<n);
    Dec table[total];u32 sum=0;
    for(u32 i=0;i<256;i++) {
        const u32 f=in.u16();require(sum+f<=total);
        const Dec d={std::uint16_t(f),std::uint16_t(sum),byte(i)};
        for(u32 j=0;j<f;j++)table[sum+j]=d;
        sum+=f;
    }
    require(sum==total);
    u32 state[4];
    for(u32 &v:state){v=in.u32le();require(v>=lower && v<(lower<<8));}
    auto p=in.take(len);const auto end=p+len;
    for(size_t i=0;i<n;i++) {
        u32 v=state[i&3],idx=v&(total-1);
        const Dec &r=table[idx];dst[i]=r.symbol;
        v=r.freq*(v>>bits)+idx-r.base;
        while(v<lower){require(p<end);v=(v<<8)|*p++;}
        state[i&3]=v;
    }
    require(p==end);
    for(auto v:state)require(v==lower);
}
template <bool gather> inline void transpose(byte *flat,byte *blocks,size_t rows,size_t step,size_t width) {
    if(width==1) {
        for(size_t i=0;i<rows;i++){
            if constexpr(gather)flat[i]=blocks[i*step];else blocks[i*step]=flat[i];
        }
        return;
    }
    for(size_t i=0;i<rows;i++) {
        if constexpr(gather)std::memcpy(flat+i*width,blocks+i*step,width);
        else std::memcpy(blocks+i*step,flat+i*width,width);
    }
}
}
inline std::vector<uint8_t> encode(int type,const uint8_t *src,size_t nbytes) {
    using namespace coding;
    require(supports(type) && nbytes<=max_size && (src||!nbytes));
    Bytes out;out.reserve(nbytes+32);
    put32(out,0x01434d47u);out.push_back(byte(type));put32(out,u32(nbytes));put32(out,crc(src,nbytes));
    size_t step=stride(type),rows=nbytes/step,at=0;
    Bytes flat;
    if(rows)for(auto p=planes(type);*p;p++) {
        size_t w=*p;flat.resize(rows*w);
        transpose<true>(flat.data(),const_cast<byte*>(src)+at,rows,step,w);
        plane_encode(out,flat.data(),rows*w);at+=w;
    }
    if(rows*step<nbytes)out.insert(out.end(),src+rows*step,src+nbytes);
    put32(out,crc(out.data(),out.size()));return out;
}
inline void decode(int type,const uint8_t *compressed,size_t compressed_bytes,uint8_t *dst,size_t nbytes) {
    using namespace coding;
    require(supports(type)&& nbytes<=max_size && (dst||!nbytes) && compressed && compressed_bytes>=17 && compressed_bytes<=nbytes+25);
    Cursor in{compressed,compressed_bytes-4};
    require(crc(compressed,in.left)==get32(compressed+in.left));
    require(in.u32le()==0x01434d47u && *in.take(1)==type && in.u32le()==nbytes);
    u32 check=in.u32le();
    size_t step=stride(type),rows=nbytes/step,at=0;
    Bytes flat;
    if(rows)for(auto p=planes(type);*p;p++) {
        size_t w=*p;flat.resize(rows*w);
        plane_decode(in,flat.data(),flat.size());
        transpose<false>(flat.data(),dst+at,rows,step,w);at+=w;
    }
    if(nbytes>rows*step)std::memcpy(dst+rows*step,in.take(nbytes-rows*step),nbytes-rows*step);
    require(!in.left && crc(dst,nbytes)==check);
}
}
