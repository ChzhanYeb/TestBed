#include "../oplib/flash_attention/flash_attention_op.cuh"
#include "../oplib/common/reference.h"
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
using namespace oplib;

template <int BR, int BC, int D, int NW>
static void run(const char* name, int M, int N, bool causal,
                const std::vector<float>& hQ, const std::vector<float>& hK,
                const std::vector<float>& hV, const std::vector<float>& hRef,
                float scale, int iters) {
    float *dQ, *dK, *dV, *dO;
    cudaMalloc(&dQ,(size_t)M*D*4); cudaMalloc(&dK,(size_t)N*D*4);
    cudaMalloc(&dV,(size_t)N*D*4); cudaMalloc(&dO,(size_t)M*D*4);
    cudaMemcpy(dQ,hQ.data(),(size_t)M*D*4,cudaMemcpyHostToDevice);
    cudaMemcpy(dK,hK.data(),(size_t)N*D*4,cudaMemcpyHostToDevice);
    cudaMemcpy(dV,hV.data(),(size_t)N*D*4,cudaMemcpyHostToDevice);
    constexpr int SMEM = (BR*(D+4)+BC*(D+4)+D*(BC+4)+BR*(BC+4))*4;
    constexpr int BLOCK = NW*32;
    flash_attn_prepare<BR,BC,D,NW,false>();
    flash_attn_prepare<BR,BC,D,NW,true>();
    dim3 g((M+BR-1)/BR);
    auto launch = [&]{
        cudaMemset(dO, 0, (size_t)M*D*4);
        if (causal) flash_attn_kernel<BR,BC,D,NW,true ><<<g,BLOCK,SMEM>>>(dQ,dK,dV,dO,M,N,scale,0);
        else        flash_attn_kernel<BR,BC,D,NW,false><<<g,BLOCK,SMEM>>>(dQ,dK,dV,dO,M,N,scale,0);
    };
    for (int i=0;i<3;++i) launch();
    cudaError_t e = cudaDeviceSynchronize();
    std::vector<float> got((size_t)M*D);
    cudaMemcpy(got.data(), dO, (size_t)M*D*4, cudaMemcpyDeviceToHost);
    double ma=0; int bad=0; size_t first_bad=(size_t)-1; int bad_rows=0;
    std::vector<int> rowbad(M,0);
    for (size_t i=0;i<got.size();++i){ double d=std::fabs((double)got[i]-(double)hRef[i]);
        if(d>ma)ma=d; if(d>1e-4){++bad; if(first_bad==(size_t)-1)first_bad=i; rowbad[i/D]=1;} }
    for (int r=0;r<M;++r) bad_rows += rowbad[r];
    cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    std::vector<float> ts;
    for (int it=0; it<iters; ++it) { cudaEventRecord(e0); launch(); cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms=0; cudaEventElapsedTime(&ms,e0,e1); ts.push_back(ms); }
    std::sort(ts.begin(), ts.end());
    double tflops = 4.0*M*N*D/(ts[ts.size()/2]*1e-3)/1e12;
    printf("%-24s SMEM=%6d BLK=%3d  med=%9.6f ms  TFLOP/s=%6.2f  maxabs=%.3e bad=%d/%zu badrows=%d/%d err=%s\n",
           name, SMEM, BLOCK, ts[ts.size()/2], tflops, ma, bad, got.size(), bad_rows, M, cudaGetErrorString(e));
    if (bad) { size_t r0 = first_bad/D;
        printf("      first_bad row=%zu col=%zu  got=%.5g ref=%.5g\n", r0, first_bad%D, got[first_bad], hRef[first_bad]); }
    cudaFree(dQ);cudaFree(dK);cudaFree(dV);cudaFree(dO);
}

static void fill(std::vector<float>& v, uint32_t seed) {
    uint32_t sd = seed;
    auto nx=[&]{ sd=sd*1664525u+1013904223u; return (float)((sd>>8)/(double)(1<<24)); };
    for (auto& x : v) x = nx()*2-1;
}

int main(int argc, char** argv) {
    int M = argc>1?atoi(argv[1]):512;
    int N = argc>2?atoi(argv[2]):512;
    const bool causal = argc>3 && std::string(argv[3])=="causal";
    for (int D : {64, 128}) {
        const float sc = 1.f/std::sqrt((float)D);
        std::vector<float> hQ((size_t)M*D), hK((size_t)N*D), hV((size_t)N*D), hR((size_t)M*D,0.f);
        fill(hQ, 20240607u+M*7+N*13+D); fill(hK, 991u+M+N+D); fill(hV, 7717u+M*3+N*5+D);
        ref::attention(hQ.data(),hK.data(),hV.data(),hR.data(),M,N,D,causal,0,sc);
        printf("=== M=%d N=%d D=%d causal=%d ===\n", M, N, D, (int)causal);
        if (D == 64) {
            run<32,32,64,1>("BR32 BC32 NW1", M,N,causal,hQ,hK,hV,hR,sc,20);
            run<64,64,64,2>("BR64 BC64 NW2", M,N,causal,hQ,hK,hV,hR,sc,20);
            run<128,64,64,2>("BR128 BC64 NW2",M,N,causal,hQ,hK,hV,hR,sc,20);
            run<256,64,64,2>("BR256 BC64 NW2",M,N,causal,hQ,hK,hV,hR,sc,20);
        } else {
            run<64,64,128,2>("BR64 BC64 NW2 D128", M,N,causal,hQ,hK,hV,hR,sc,20);
            run<128,64,128,2>("BR128 BC64 NW2 D128",M,N,causal,hQ,hK,hV,hR,sc,20);
            run<64,128,128,4>("BR64 BC128 NW4 D128", M,N,causal,hQ,hK,hV,hR,sc,20);
            run<128,128,128,4>("BR128 BC128 NW4 D128",M,N,causal,hQ,hK,hV,hR,sc,20);
        }
    }
    return 0;
}