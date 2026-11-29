#include "../oplib/flash_attention/flash_attention_op.cuh"
#include "../oplib/common/reference.h"
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
using namespace oplib;
template <int BR,int BC,int D,int NW>
void go(const char* tag,int M,int N,bool causal){
  const float sc=1.f/std::sqrt((float)D);
  std::vector<float> hQ((size_t)M*D),hK((size_t)N*D),hV((size_t)N*D),hR((size_t)M*D,0.f);
  uint32_t sd=7919u; auto nx=[&]{sd=sd*1664525u+1013904223u; return (float)((sd>>8)/(double)(1<<24));};
  for(auto&x:hQ)x=nx()*2-1; for(auto&x:hK)x=nx()*2-1; for(auto&x:hV)x=nx()*2-1;
  ref::attention(hQ.data(),hK.data(),hV.data(),hR.data(),M,N,D,causal,0,sc);
  float *dQ,*dK,*dV,*dO;
  cudaMalloc(&dQ,(size_t)M*D*4);cudaMalloc(&dK,(size_t)N*D*4);
  cudaMalloc(&dV,(size_t)N*D*4);cudaMalloc(&dO,(size_t)M*D*4);
  cudaMemcpy(dQ,hQ.data(),(size_t)M*D*4,cudaMemcpyHostToDevice);
  cudaMemcpy(dK,hK.data(),(size_t)N*D*4,cudaMemcpyHostToDevice);
  cudaMemcpy(dV,hV.data(),(size_t)N*D*4,cudaMemcpyHostToDevice);
  constexpr int SMEM=(BR*(D+4)+BC*(D+4)+D*(BC+4)+BR*(BC+4))*4;
  flash_attn_prepare<BR,BC,D,NW,false>(); flash_attn_prepare<BR,BC,D,NW,true>();
  dim3 g((M+BR-1)/BR);
  auto lu=[&]{ cudaMemset(dO,0,(size_t)M*D*4);
    if(causal) flash_attn_kernel<BR,BC,D,NW,true ><<<g,NW*32,SMEM>>>(dQ,dK,dV,dO,M,N,sc,0);
    else       flash_attn_kernel<BR,BC,D,NW,false><<<g,NW*32,SMEM>>>(dQ,dK,dV,dO,M,N,sc,0); };
  for(int i=0;i<3;++i)lu();
  cudaError_t e=cudaDeviceSynchronize();
  std::vector<float> got((size_t)M*D); cudaMemcpy(got.data(),dO,(size_t)M*D*4,cudaMemcpyDeviceToHost);
  double ma=0; int bad=0; size_t fb=(size_t)-1; std::vector<int> rb(M,0);
  for(size_t i=0;i<got.size();++i){double d=std::fabs((double)got[i]-(double)hR[i]);
    if(d>ma)ma=d; if(d>1e-4){++bad; if(fb==(size_t)-1)fb=i; rb[i/D]=1;} }
  int nbr=0; for(int r=0;r<M;++r) nbr+=rb[r];
  if (bad) { printf("      first_bad=%zu row=%zu col=%zu badrows=%d/%d\n", fb, fb/D, fb%D, nbr, M);
    size_t r0=fb/D; printf("      got row%zu:", r0); for(int c=0;c<8;++c) printf(" %.5g", got[r0*D+c]);
    printf("\n      ref row%zu:", r0); for(int c=0;c<8;++c) printf(" %.5g", hR[r0*D+c]); printf("\n"); }
  cudaEvent_t e0,e1; cudaEventCreate(&e0);cudaEventCreate(&e1);
  std::vector<float> ts;
  for(int it=0;it<15;++it){cudaEventRecord(e0);lu();cudaEventRecord(e1);cudaEventSynchronize(e1);
    float ms=0;cudaEventElapsedTime(&ms,e0,e1);ts.push_back(ms);}
  std::sort(ts.begin(),ts.end());
  double tf=4.0*M*N*D/(ts[ts.size()/2]*1e-3)/1e12;
  printf("%-22s M=%4d N=%4d D=%3d caus=%d  SMEM=%6d  med=%9.6f ms  TFLOP/s=%6.2f  maxabs=%.2e bad=%d/%zu err=%s\n",
     tag,M,N,D,(int)causal,SMEM,ts[ts.size()/2],tf,ma,bad,got.size(),cudaGetErrorString(e));
  cudaFree(dQ);cudaFree(dK);cudaFree(dV);cudaFree(dO);
}
int main(){
  for(int sz : {512,1024,2048}){
    go<64,64,64,1>("V1 BR64 BC64 NW1",sz,sz,false);
    go<64,64,64,2>("V2 BR64 BC64 NW2",sz,sz,false);
    go<128,64,64,2>("V3 BR128 BC64 NW2",sz,sz,false);
  }
  for(int sz : {1024,2048}){ go<64,64,64,2>("causal BR64 BC64 NW2",sz,sz,true); }
  for(int sz : {1024,2048}){ go<64,64,128,2>("D128 BR64 BC64 NW2",sz,sz,false); }
  return 0;
}