#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstring>
// 16 separate rows per vector. Distances in R^4, biased by the group's
// quadratic form. This also handles Euclidean Lloyd assignment.
using namespace std;
static inline void argmin16(const float *w,const float *x,int*out){
    float best[16];for(int t=0;t<16;t++){best[t]=INFINITY;out[t]=0;}
    for(int c=0;c<256;c++,w+=5){
        #pragma omp simd
        for(int t=0;t<16;t++){
            float d=w[4]+w[0]*x[t]+w[1]*x[t+16]+w[2]*x[t+32]+w[3]*x[t+48];
            out[t]=(d<best[t])?c:out[t];best[t]=min(d,best[t]);
        }
    }
}
extern "C" void nearest(int n,int g,const float* z,const float* cb,uint8_t* codes){
    #pragma omp parallel for schedule(dynamic)
    for(int j=0;j<g;j++){
        float w[256*5];
        for(int c=0;c<256;c++){
            float q=0;
            for(int k=0;k<4;k++){float a=cb[(j*256+c)*4+k];q+=a*a;w[c*5+k]=-2*a;}
            w[c*5+4]=q;
        }
        for(int i=0;i<n;i+=16){
            float x[64]={};int idx[16];
            for(int t=0;t<min(16,n-i);t++)for(int k=0;k<4;k++)x[k*16+t]=z[((i+t)*g+j)*4+k];
            argmin16(w,x,idx);
            for(int t=0;t<min(16,n-i);t++)codes[(i+t)*g+j]=idx[t];
        }
    }
}
// h = (z_decoded - z_opt) A. One sweep by block coordinate minimization.
extern "C" long icd(int n,int g,const float* w,const float* a,uint8_t* codes,float*h,const uint8_t *active){
    const int r=g*4;long change=0;
    #pragma omp parallel for reduction(+:change) schedule(static)
    for(int i=0;i<n;i+=16){
        for(int j=0;j<g;j++){
            float x[64]={};int idx[16];
            const float* book=w+j*256*5;
            for(int t=0;t<min(16,n-i);t++){
                const float* old=book+5*codes[(i+t)*g+j];
                for(int k=0;k<4;k++){
                    float y=h[(i+t)*r+j*4+k];
                    for(int s=0;s<4;s++)y-=old[s]*a[(j*4+s)*r+j*4+k];
                    x[k*16+t]=y*2;
                }
            }
            argmin16(book,x,idx);
            for(int t=0;t<min(16,n-i);t++){
                if(j>=active[i+t])continue;
                auto &id=codes[(i+t)*g+j];if(id==idx[t])continue;
                float d[4];for(int k=0;k<4;k++)d[k]=book[idx[t]*5+k]-book[id*5+k];
                id=idx[t];change++;
                float* p=h+(i+t)*r;
                const float* l=a+j*4*r;
                #pragma omp simd
                for(int k=0;k<r;k++)p[k]+=d[0]*l[k]+d[1]*l[k+r]+d[2]*l[k+2*r]+d[3]*l[k+3*r];
            }
        }
    }
    return change;
}
