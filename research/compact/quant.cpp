#include "ggml.h"
#include <vector>
#include <cassert>
#include <cstring>
extern "C" void convert(int s,int t,const char* x,char* y,int n,int d){
 ggml_type a=(ggml_type)s,b=(ggml_type)t;
 auto sa=ggml_row_size(a,d),sb=ggml_row_size(b,d);
 auto f=ggml_get_type_traits(a)->to_float;
 ggml_quantize_init(b);
 #pragma omp parallel num_threads(6)
 {
 std::vector<float> v(d);
 #pragma omp for schedule(static)
 for(int i=0;i<n;i++){
 if(s==0)memcpy(v.data(),x+i*sa,d*4);else f(x+i*sa,v.data(),d);
 if(t==0)memcpy(y+i*sb,v.data(),d*4);else {auto z=ggml_quantize_chunk(b,v.data(),y+i*sb,0,1,d,nullptr);assert(z==sb);}
 }
 }
}
