/* SPDX-License-Identifier: Apache-2.0
 * Adapted from NVIDIA Aerial's cuPHY/src/cuphy/error_correction/ldpc_encode.cu
 * (Copyright 2025-2026 NVIDIA CORPORATION & AFFILIATES).
 * Fixed specialization: BG1, Z=224, Htype=3, full or 2-column-punctured output.
 * Preserve packed 32-bit rotations, two accumulators, 8-thread tiles and
 * the main parity equations; replace CUDA-specific descriptors, cooperative
 * groups and warp sync with HIP block indexing and uniform block barriers.
 */
#ifdef AERIAL_NATIVE_KERNEL
#include <vx_spawn2.h>
#include "native_args.h"
#define __device__
#else
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#endif

static constexpr unsigned Z=224, W=7, Kb=22, M=46, N=68, NNZ=316, TILE=8;

#define CHECK(expr) do { hipError_t e=(expr); if (e!=hipSuccess) { \
  std::fprintf(stderr,"HIP %s: %s\n",#expr,hipGetErrorString(e)); std::exit(2); } } while (0)

// Aerial funnel_shifted_bits<num_tdbv> for Z divisible by 32, using
// standard integer shifts instead of NVIDIA's __funnelshift_r intrinsic.
__device__ static inline uint32_t rotated_bits(unsigned shift, unsigned word,
                                               const uint32_t* in) {
    unsigned lid=(word+shift/32u)%W;
    unsigned hid=(lid+1u)%W;
    unsigned rem=shift%32u;
    uint32_t lo=in[lid], hi=in[hid];
    return rem ? ((lo>>rem) | (hi<<(32u-rem))) : lo;
}

// Aerial block_multiply_in_bit: map a row to a tile, a packed word to a lane.
template<unsigned ROW_BASE, bool ACCUM>
__device__ static inline void block_multiply(unsigned first, unsigned last,
        const uint32_t* in, uint32_t* out, const uint32_t* rows,
        const uint32_t* cols, const uint32_t* shifts) {
    unsigned lane=threadIdx.x%TILE, tile=threadIdx.x/TILE;
    unsigned tiles=blockDim.x/TILE;
    for (unsigned r=ROW_BASE+tile; r<M; r+=tiles) {
        for (unsigned w=lane; w<W; w+=TILE) {
            unsigned e=rows[r], end=rows[r+1];
            uint32_t v0=0, v1=0;
            for (; e+1<end; e+=2) {
                unsigned c0=cols[e], c1=cols[e+1];
                if (c0>=first && c0<last)
                    v0 ^= rotated_bits(shifts[e], w, in+(c0-first)*W);
                if (c1>=first && c1<last)
                    v1 ^= rotated_bits(shifts[e+1], w, in+(c1-first)*W);
            }
            v0 ^= v1;
            if (e<end && cols[e]>=first && cols[e]<last)
                v0 ^= rotated_bits(shifts[e], w, in+(cols[e]-first)*W);
            unsigned i=r*W+w;
            out[i]=ACCUM ? out[i]^v0 : v0;
        }
    }
    __syncthreads();
}

#ifdef AERIAL_NATIVE_KERNEL
__kernel void kernel_main(native_args_t* __UNIFORM__ arg) {
    const uint32_t* input=reinterpret_cast<const uint32_t*>(arg->input_addr);
    uint32_t* output=reinterpret_cast<uint32_t*>(arg->output_addr);
    const uint32_t* table=reinterpret_cast<const uint32_t*>(arg->table_addr);
    unsigned puncture=arg->puncture;
    uint32_t* sbuf=reinterpret_cast<uint32_t*>(__local_mem());
#else
__global__ void aerial_ldpc_z224(const uint32_t* input, uint32_t* output,
                                const uint32_t* table, uint32_t* scratch, unsigned puncture) {
#ifdef AERIAL_USE_HIP_LOCAL
    extern __shared__ uint32_t sbuf[];
#else
    // Compatibility fallback: current PoCL rejects HIP local-address-space GEPs.
    // Give each workgroup its own global scratch area. Do not interpret its
    // performance as the original Aerial on-chip shared-memory performance.
    uint32_t* sbuf=scratch+blockIdx.x*N*W;
#endif
#endif
    uint32_t* d=sbuf+Kb*W;
    const uint32_t* rows=table;
    const uint32_t* cols=rows+M+1;
    const uint32_t* shifts=cols+NNZ;
    unsigned id=threadIdx.x;

    // Aerial step 1: load one complete code block into on-chip shared memory.
    for (unsigned i=id; i<Kb*W; i+=blockDim.x)
        sbuf[i]=input[blockIdx.x*Kb*W+i];
    __syncthreads();

    // Aerial step 2: multiply all rows by the systematic columns.
    block_multiply<0,false>(0,Kb,sbuf,d,rows,cols,shifts);

    // Aerial step 3: solve main four parity columns (BG1 iLS=3, Htype=3).
    // The seven active lanes can span multiple Vortex 4-thread warps.
    // Keep synchronization uniform across the entire workgroup.
    uint32_t d0=0, d1=0, d2=0;
    if (id<W) {
        d0=d[id]; d1=d[id+W]; d2=d[id+2*W];
        d[id]=d0^d1^d2^d[id+3*W];
    }
    __syncthreads();
    if (id<W) {
        uint32_t m0=d[id];
        uint32_t m1=d0^rotated_bits(1,id,d);
        uint32_t m2=d1^m0^m1;
        uint32_t m3=d2^m2;
        d[id+W]=m1; d[id+2*W]=m2; d[id+3*W]=m3;
    }
    __syncthreads();

    // Aerial step 4: accumulate the four main parity columns into rows 4..45.
    block_multiply<4,true>(Kb,Kb+4,d,d,rows,cols,shifts);

    // Aerial step 5: write the systematic code and parity; optional puncture.
    unsigned offset=puncture ? 2*W : 0;
    unsigned nwords=N*W-offset;
    for (unsigned i=id; i<nwords; i+=blockDim.x)
        output[blockIdx.x*nwords+i]=sbuf[i+offset];
}

#ifndef AERIAL_NATIVE_KERNEL
static std::vector<uint32_t> read_words(const std::string& f) {
    std::ifstream in(f,std::ios::binary|std::ios::ate);
    if (!in) { std::fprintf(stderr,"Unable to read %s\n",f.c_str()); std::exit(2); }
    auto n=in.tellg();
    if (n<0 || n%4) std::exit(2);
    std::vector<uint32_t> a((size_t)n/4);
    in.seekg(0); in.read(reinterpret_cast<char*>(a.data()),n);
    if (!in) std::exit(2);
    return a;
}

int main(int argc,char** argv) {
    if (argc!=6) {
        std::fprintf(stderr,"usage: %s data_dir cases offset puncture block_threads\n",argv[0]); return 2;
    }
    std::string dir=argv[1];
    unsigned cases=std::stoul(argv[2]), off=std::stoul(argv[3]);
    unsigned puncture=std::stoul(argv[4]), nt=std::stoul(argv[5]);
    auto in=read_words(dir+"/input.bin"), ref=read_words(dir+"/reference.bin");
    auto table=read_words(dir+"/table.bin");
    if (!cases || puncture>1 || nt<TILE || nt%TILE ||
        off+cases>in.size()/(Kb*W) || ref.size()/(N*W)!=in.size()/(Kb*W) ||
        table.size()!=M+1+2*NNZ) return 2;
    hipDeviceProp_t p{};
    int dev=0;
    CHECK(hipGetDevice(&dev)); CHECK(hipGetDeviceProperties(&p,dev));
    if (nt>(unsigned)p.maxThreadsPerBlock) return 2;
    std::printf("DEVICE=%s max_threads=%d warp_size=%d BG1 Zc224 cases=%u offset=%u puncture=%u threads_per_block=%u\n",
                p.name,p.maxThreadsPerBlock,p.warpSize,cases,off,puncture,nt);
    if (std::string(p.name).find("Vortex")==std::string::npos) {
        std::fprintf(stderr,"Refusing to run on non-Vortex device.\n"); return 2;
    }
    unsigned skip=puncture?2*W:0, outwords=N*W-skip;
    size_t inbytes=cases*Kb*W*sizeof(uint32_t), outbytes=cases*outwords*sizeof(uint32_t);
    uint32_t *d_in=nullptr,*d_out=nullptr,*d_tab=nullptr,*d_scratch=nullptr;
    CHECK(hipMalloc((void**)&d_in,inbytes)); CHECK(hipMalloc((void**)&d_out,outbytes));
    CHECK(hipMalloc((void**)&d_tab,table.size()*sizeof(uint32_t)));
    CHECK(hipMalloc((void**)&d_scratch,cases*N*W*sizeof(uint32_t)));
    CHECK(hipMemcpy(d_in,in.data()+off*Kb*W,inbytes,hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_tab,table.data(),table.size()*sizeof(uint32_t),hipMemcpyHostToDevice));
    CHECK(hipMemset(d_out,0xa5,outbytes));
    auto t0=std::chrono::steady_clock::now();
#ifdef AERIAL_USE_HIP_LOCAL
    aerial_ldpc_z224<<<dim3(cases),dim3(nt),N*W*sizeof(uint32_t),0>>>(d_in,d_out,d_tab,d_scratch,puncture);
#else
    aerial_ldpc_z224<<<dim3(cases),dim3(nt),0,0>>>(d_in,d_out,d_tab,d_scratch,puncture);
#endif
    CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
    auto t1=std::chrono::steady_clock::now();
    std::vector<uint32_t> actual(cases*outwords);
    CHECK(hipMemcpy(actual.data(),d_out,outbytes,hipMemcpyDeviceToHost));
    unsigned errors=0, syndrome=0;
    for (unsigned cb=0; cb<cases; ++cb) {
        auto base=(off+cb)*N*W;
        for (unsigned i=0;i<outwords;++i) {
            uint32_t a=actual[cb*outwords+i], b=ref[base+skip+i];
            if (a!=b) {
                if (errors<8) std::fprintf(stderr,"cb=%u word=%u actual=%08x ref=%08x\n",cb,i,a,b);
                ++errors;
            }
        }
        // Also check all 46*224 parity equations on the actual device output.
        auto bit=[&](unsigned c,unsigned t) {
            unsigned i=c*W+t/32;
            uint32_t v=i<skip?in[(off+cb)*Kb*W+i]:actual[cb*outwords+i-skip];
            return (v>>(t%32))&1u;
        };
        for (unsigned r=0;r<M;++r) for (unsigned t=0;t<Z;++t) {
            unsigned x=0;
            for (unsigned e=table[r];e<table[r+1];++e)
                x^=bit(table[M+1+e],(t+table[M+1+NNZ+e])%Z);
            syndrome+=x;
        }
    }
    CHECK(hipFree(d_scratch)); CHECK(hipFree(d_tab)); CHECK(hipFree(d_out)); CHECK(hipFree(d_in));
    double ms=std::chrono::duration<double,std::milli>(t1-t0).count();
    std::printf("RESULT cases=%u output_bits_per_cb=%u compared_bits=%u word_errors=%u syndrome_violations=%u launch_sync_wall_ms=%.3f\n",
                cases,outwords*32,cases*outwords*32,errors,syndrome,ms);
    std::puts((errors||syndrome)?"FAILED!":"PASSED!");
    return errors||syndrome?1:0;
}
#endif
