#include <cmath>
// Adam, bias corrected. Weight decay is zero.
extern "C" void update(int n,float*p,const float*g,float*m,float*v,float k,float lr,float a,float b){
 #pragma omp parallel for simd schedule(static)
 for(int i=0;i<n;i++){
   float x=k*g[i];
   m[i]=0.9f*m[i]+0.1f*x;v[i]=0.999f*v[i]+0.001f*x*x;
   p[i]-=(lr*a)*m[i]/(sqrtf(b*v[i])+1e-8f);
 }
}
