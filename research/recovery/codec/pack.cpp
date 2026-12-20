// Reversible GGUF transport, not an inference format.
#include "../../compact/runtime/codec.hpp"
#include <zstd.h>
#include <fstream>
#include <cstdio>
#include <string>
using namespace compact::coding;
using std::string;
constexpr u32 cap=4<<20, raw=999, zstd=998;
constexpr char magic[]="GGRARC1";
void readall(FILE*f,void*b,size_t n){require(fread(b,1,n,f)==n);}
void writeall(FILE*f,const void*b,size_t n){require(fwrite(b,1,n,f)==n);}
void put(FILE*f,u32 v){Bytes b; put32(b,v);writeall(f,b.data(),4);}
u32 get(FILE*f){byte b[4];readall(f,b,4);return get32(b);}
size_t step(u32 t){return t==13?176:t==12?144:t==2?18:t==3?20:t==30?2:t==0?4:1;}
// Absolute binary16 value in units of 2^-24. Reserved exponents are
// deterministic too. Prediction only affects the permutation of codes.
u64 mag(byte*p){
    unsigned e=(p[1]>>2)&31, a=p[0]+((p[1]&3)<<8);
    return e?u64(1024+a)<<(e-1):a;
}
template<bool packing> void transform(u32 t,Bytes &b,Bytes &data){
    size_t d=step(t),n=b.size()/d;
    require(n*d==b.size() && (t==2||t==3||t==12||t==13||t==30));
    Cursor cur{data.data(),data.size()};
    auto code=[&](Bytes&x){
        if constexpr(packing)plane_encode(data,x.data(),x.size());
        else plane_decode(cur,x.data(),x.size());
    };
    for(size_t j=0;j<(t==2||t==30?2:4);++j){
        Bytes col(n);
        if constexpr(packing)transpose<true>(col.data(),b.data()+j,n,d,1);
        code(col);
        if constexpr(!packing)transpose<false>(col.data(),b.data()+j,n,d,1);
    }
    if(t==2){
        // High-magnitude blocks tend to have narrower distributions.
        constexpr int bins=6;
        unsigned hist[256]={},bucket[256]={};
        auto key=[](const byte*p){return ((p[1]&127)<<1)+(p[0]>>7);};
        for(size_t i=0;i<n;i++)hist[key(&b[i*d])]++;
        size_t count[bins]={},at[bins]={},prior=0;
        for(int j=0;j<256;j++){
            bucket[j]=(prior*2+hist[j])*bins/(n*2);
            if(hist[j])count[bucket[j]]+=hist[j];
            prior+=hist[j];
        }
        Bytes group[bins];
        for(int j=0;j<bins;j++){
            group[j].resize(count[j]*16);
            if constexpr(!packing)if(count[j])code(group[j]);
        }
        for(size_t i=0;i<n;i++){
            byte*p=&b[i*d];unsigned k=bucket[key(p)];byte*q=group[k].data()+at[k];at[k]+=16;
            if constexpr(packing)memcpy(q,p+2,16);else memcpy(p+2,q,16);
        }
        if constexpr(packing)for(auto &x:group)if(!x.empty())code(x);
    }else if(t!=30){
        if(t!=3)for(size_t j=4;j<16;j+=4){
            Bytes col(4*n);
            if constexpr(packing)transpose<true>(col.data(),b.data()+j,n,d,4);
            code(col);
            if constexpr(!packing)transpose<false>(col.data(),b.data()+j,n,d,4);
        }
        const unsigned groups=t==3?1:8,mask=t==13?31:15;
        Bytes codewords(n*groups*32);
        if constexpr(!packing)code(codewords);
        for(size_t i=0;i<n;i++){
            byte*p=&b[i*d],*s=p+4,*hi=p+16;
            const u64 a=mag(p),m=mag(p+2);
            if constexpr(!packing)memset(p+(t==3?4:16),0,d-(t==3?4:16));
            for(unsigned g=0;g<groups;g++){
                u64 mul=a,sub=m;
                if(t!=3) {
                    mul*=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
                    sub*=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
                }
                const unsigned center=mul?std::min<u64>(mask,(sub+mul/2)/mul):0;
                auto *dst=&codewords[(i*groups+g)*32];
                auto *lo=p+(t==3?4:t==13?48:16)+(g/2)*32;
                for(unsigned j=0;j<32;j++){
                    unsigned k=t==3?j%16:j,shift=t==3?(j/16)*4:(g&1)*4;
                    if constexpr(packing) {
                        unsigned q=(lo[k]>>shift)&15;
                        if(t==13)q|=((hi[j]>>g)&1)<<4;
                        dst[j]=(q-center)&mask;
                    } else {
                        require(dst[j]<=mask);
                        unsigned q=(dst[j]+center)&mask;
                        lo[k]|=byte((q&15)<<shift);
                        if(t==13)hi[j]|=byte((q>>4)<<g);
                    }
                }
            }
        }
        if constexpr(packing)code(codewords);
    }
    if constexpr(!packing)require(!cur.left);
}
void packfile(FILE*f,FILE*out,const string&layout){
    std::ifstream l(layout);u64 lo,hi,pos=0;
    require(bool(l>>lo>>hi)&&hi>=lo);
    writeall(out,magic,8);
    auto range=[&](u32 type,u64 len){
        if(type!=0&&type!=2&&type!=3&&type!=12&&type!=13&&type!=30)type=zstd;
        u64 stored=0,orig=len;
        while(len){
            u32 t=type;size_t n=std::min<u64>(cap,len),d=step(t);
            n-=n%d;
            if(!n){t=raw;n=len;}
            Bytes b(n),e;readall(f,b.data(),n);
            if(t==zstd){
                e.resize(ZSTD_compressBound(n));
                size_t z=ZSTD_compress(e.data(),e.size(),b.data(),n,5);
                require(!ZSTD_isError(z));e.resize(z);
            }else if(t==0)e=compact::encode(t,b.data(),n);
            else if(t!=raw)transform<true>(t,b,e);
            if(t==raw||e.size()>=n){t=raw;e=b;}
            put(out,t);put(out,n);put(out,e.size());put(out,crc(b.data(),n));
            writeall(out,e.data(),e.size());stored+=16+e.size();len-=n;pos+=n;
        }
        if(orig)fprintf(stderr,"%u %llu %llu\n",type,(unsigned long long)orig,(unsigned long long)stored);
    };
    // E2B text GGUF prefix ends in [1536 x 8960 BF16][256 f32].
    // An incorrect geometry assumption changes ratio only, never the bytes.
    constexpr u64 bf=1536ull*8960*2,norm=256*4;
    if(lo>bf+norm){
        range(zstd,lo-bf-norm);
        range(30,bf);range(0,norm);
    }else range(zstd,lo);
    range(13,hi-lo);
    u32 type;u64 at,len;
    while(l>>type){require(bool(l>>at>>len)&&at>=pos);range(zstd,at-pos);range(type,len);}
    require(l.eof()&&fgetc(f)==EOF&&feof(f));put(out,0xFFFFFFFFu);
}
void decodefile(FILE*f,FILE*out,bool verify){
    byte sig[8];readall(f,sig,8);require(memcmp(sig,magic,8)==0);
    for(;;){
        u32 t=get(f);if(t==0xFFFFFFFFu)break;
        u32 n=get(f),z=get(f),check=get(f);
        require(n&&n<=cap&&z&&z<=n);Bytes e(z),b(n);readall(f,e.data(),z);
        if(t==raw){require(z==n);b=e;}
        else if(t==zstd)require(ZSTD_decompress(b.data(),n,e.data(),z)==n);
        else if(t==0)compact::decode(t,e.data(),z,b.data(),n);
        else transform<false>(t,b,e);
        require(crc(b.data(),n)==check);
        if(verify){Bytes v(n);readall(out,v.data(),n);require(v==b);}
        else writeall(out,b.data(),n);
    }
    require(fgetc(f)==EOF&&feof(f));
    if(verify)require(fgetc(out)==EOF&&feof(out));
}
int main(int argc,char**argv){
    string mode=argc>1?argv[1]:"";bool verify=mode=="verify",pack=mode=="pack";
    if(!((pack&&argc==5)||((verify||mode=="unpack")&&argc==4))){
        fprintf(stderr,"pack in.gguf out.arc in.layout | unpack in.arc out.gguf | verify in.arc original.gguf\n");return 2;
    }
    FILE*f=fopen(argv[2],"rb");if(!f){perror(argv[2]);return 1;}
    FILE*out=fopen(argv[3],verify?"rb":"wbx");if(!out){perror(argv[3]);return 1;}
    try{
        if(pack)packfile(f,out,argv[4]);else decodefile(f,out,verify);
        require(fclose(out)==0);fclose(f);return 0;
    }catch(const std::exception&e){
        if(!verify)remove(argv[3]);
        fprintf(stderr,"%s failed. Check source bytes, layout, integrity and disk. %s\n",argv[1],e.what());return 1;
    }
}
