/* SPDX-License-Identifier: Apache-2.0
 * Fixed-profile native Vortex adaptation of Aerial cuPHY's
 * channel_eq/channel_eq.cu (1x1 legacy regularized ZF),
 * soft_demapper/soft_demapper.cuh (LLR_16QAM<float,__half>), and
 * descrambling/descrambling.cuh / .cu (gold32 and sign adjustment).
 * Keep FP16 rounding at the original half operations; RV32IMAF Vortex
 * does not provide NVIDIA half2 instructions.
 */
#include <vx_spawn2.h>
#include "args.h"

constexpr unsigned F=600,SYM=13,CARRIER=1272,RX_SYM=14;
constexpr unsigned ALL_RE=F*SYM,VALID_RE=6900,LLR_COUNT=VALID_RE*4;
constexpr unsigned PAD_WORDS=ALL_RE*4,COMPACT_WORDS=VALID_RE*4;
constexpr unsigned GOLD_WORDS=(LLR_COUNT+31)/32;
constexpr float R=3981.071705534973f;

static inline uint32_t bits(float f){return __builtin_bit_cast(uint32_t,f);}
static inline float fp(uint32_t u){return __builtin_bit_cast(float,u);}
static inline float absolute(float f){return fp(bits(f)&0x7fffffffu);}

static inline uint16_t to_half(float f) {
    uint32_t x=bits(f),sign=(x>>16)&0x8000u,exp=(x>>23)&255u,m=x&0x7fffffu;
    if(exp==255) return uint16_t(sign|0x7c00u|(m?0x0200u:0u));
    int e=int(exp)-112;
    if(e>=31) return uint16_t(sign|0x7c00u);
    if(e<=0) {
        if(e< -10) return uint16_t(sign);
        m|=0x800000u;
        unsigned shift=14-e;
        uint32_t v=m>>shift,tail=m&((1u<<shift)-1u),halfway=1u<<(shift-1);
        v+=(tail>halfway || (tail==halfway && (v&1u)));
        return uint16_t(sign|v);
    }
    uint32_t v=m>>13,tail=m&0x1fffu;
    v+=(tail>0x1000u || (tail==0x1000u && (v&1u)));
    return uint16_t(sign|((uint32_t(e)<<10)+v));
}
static inline float from_half(uint16_t h) {
    uint32_t sign=uint32_t(h&0x8000u)<<16,e=(h>>10)&31u,m=h&1023u;
    if(e==31) return fp(sign|0x7f800000u|(m<<13));
    if(e) return fp(sign|((e+112)<<23)|(m<<13));
    if(!m) return fp(sign);
    int real_exp=-14;
    while((m&1024u)==0){m<<=1; --real_exp;}
    return fp(sign|(uint32_t(real_exp+127)<<23)|((m&1023u)<<13));
}
static inline float round_half(float x) {return from_half(to_half(x));}
static inline uint32_t pair(uint16_t a,uint16_t b){return uint32_t(a)|(uint32_t(b)<<16);}
static inline uint32_t reverse32(uint32_t x) {
    x=((x&0x55555555u)<<1)|((x>>1)&0x55555555u);
    x=((x&0x33333333u)<<2)|((x>>2)&0x33333333u);
    x=((x&0x0f0f0f0fu)<<4)|((x>>4)&0x0f0f0f0fu);
    x=((x&0x00ff00ffu)<<8)|((x>>8)&0x00ff00ffu);
    return (x<<16)|(x>>16);
}
static inline uint32_t gold32(uint32_t seed,uint32_t a,uint32_t b) {
    uint32_t s=reverse32(seed)>>1;
    s^=(s>>30)^(s>>29)^(s>>28);
    uint32_t prod=0;
    for(unsigned i=0;i<31;++i) {
        prod^=(0u-(s&1u))&b;
        uint32_t carry=(b>>30)&1u;
        b=(b<<1)^((0u-carry)&0x8000000fu);
        s>>=1;
    }
    // Same closed-form state-to-output transformation as Aerial's
    // galois31MaskLFSRWord, replacing CUDA __brev by portable bit swaps.
    const uint32_t v=prod;
    uint32_t seq=((reverse32(v)>>1)&0x0fffffffu)|
        (((v&0x4u)<<26)^((v&0x40000000u)>>2))|
        (((v&0x2u)<<28)^((v&0x40000000u)>>1)^(v&0x20000000u))|
        (((v&0x1u)<<30)^(v&0x40000000u)^((v&0x20000000u)<<1)^((v&0x10000000u)<<2));
    uint32_t next=(seq^(seq>>1)^(seq>>2)^(seq>>3))&1u;
    return a^(seq|(next<<31));
}

__kernel void kernel_main(symbol_args_t* __UNIFORM__ a) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
#if SYMBOL_STAGE==0
    // Match the historical CUDA benchmark's explicit output initialization.
    unsigned n0=a->batch*PAD_WORDS,n1=a->batch*COMPACT_WORDS;
    if(i<n0) reinterpret_cast<uint32_t*>(a->p0)[i]=0;
    if(i<n1) reinterpret_cast<uint32_t*>(a->p1)[i]=0;
#elif SYMBOL_STAGE==1
    if(i>=a->batch*F) return;
    auto h=reinterpret_cast<const float*>(a->p0)+2*i;
    auto c=reinterpret_cast<float*>(a->p1)+3*i;
    // Scalar (1 antenna, 1 layer) reduction of the regularized Gram solve.
    float hr=h[0],hi=h[1];
    // Legacy standalone benchmark uses its historical fixed inverse-noise
    // parameter; integrated frontend supplies an estimated one on device.
    float noise_inv=a->p2?reinterpret_cast<const float*>(a->p2)[1]:R;
    float mr=hr*noise_inv,mi=-hi*noise_inv;
    float g=__builtin_fmaf(mr,hr,-mi*hi)+1.0f;
    float ree=1.0f/g;
    float lam=ree<1.0f?1.0f/(1.0f-ree):10.0f;
    if(lam>10.0f)lam=10.0f;
    c[0]=(mr*ree)*lam;c[1]=(mi*ree)*lam;
    float weight=1.0f/(lam*ree);
    c[2]=weight<10000.0f?weight:10000.0f;
#elif SYMBOL_STAGE==2
    if(i>=a->batch*ALL_RE) return;
    unsigned tb=i/ALL_RE,local=i%ALL_RE,t=local/F,f=local%F;
    auto rx=reinterpret_cast<const uint32_t*>(a->p0);
    auto c=reinterpret_cast<const float*>(a->p1)+3*(tb*F+f);
    uint32_t packed=rx[(tb*RX_SYM+t)*CARRIER+f];
    float yr=from_half(uint16_t(packed)),yi=from_half(uint16_t(packed>>16));
    float zr=__builtin_fmaf(c[0],yr,-c[1]*yi);
    float zi=__builtin_fmaf(c[0],yi,c[1]*yr);
    // Match Aerial LLR_16QAM<float,__half> exactly at half-rounding points.
    float x=round_half(zr),y=round_half(zi);
    const float a2=round_half(2.0f*.3162f);
    float n=round_half(2.0f*c[2]);
    float k=round_half(n*a2);
    uint32_t l0=pair(to_half(k*x),to_half(k*y));
    uint32_t l1=pair(to_half(round_half(a2-absolute(x))*k),to_half(round_half(a2-absolute(y))*k));
    auto full=reinterpret_cast<uint32_t*>(a->p2)+4*i;
    full[0]=l0;full[1]=l1;full[2]=0;full[3]=0;
    bool dmrs=t==0||t==5||t==10;
    if(!dmrs||(f&1u)) {
        unsigned prior=(t>0)+(t>5)+(t>10);
        unsigned pos=t*F-300*prior+(dmrs?f/2:f);
        auto compact=reinterpret_cast<uint32_t*>(a->p3)+4*(tb*VALID_RE+pos);
        compact[0]=l0;compact[1]=l1;compact[2]=0;compact[3]=0;
    }
#elif SYMBOL_STAGE==3
    if(i>=a->batch*VALID_RE) return;
    auto src=reinterpret_cast<const uint32_t*>(a->p0)+4*i;
    auto dst=reinterpret_cast<float*>(a->p1)+4*i;
    uint32_t q=src[0],r=src[1];
    dst[0]=from_half(uint16_t(q)); dst[1]=from_half(uint16_t(q>>16));
    dst[2]=from_half(uint16_t(r)); dst[3]=from_half(uint16_t(r>>16));
#elif SYMBOL_STAGE==4
    if(i>=a->batch*GOLD_WORDS) return;
    unsigned tb=i/GOLD_WORDS,word=i%GOLD_WORDS;
    auto lut=reinterpret_cast<const uint32_t*>(a->p2)+2*word;
    uint32_t seq=gold32(a->cinit,lut[0],lut[1]);
    auto src=reinterpret_cast<const uint32_t*>(a->p0)+tb*LLR_COUNT;
    auto dst=reinterpret_cast<uint32_t*>(a->p1)+tb*LLR_COUNT;
    unsigned first=word*32;
    for(unsigned j=0;j<32 && first+j<LLR_COUNT;++j) {
        dst[first+j]=src[first+j]^(((seq>>j)&1u)<<31);
    }
#else
#error SYMBOL_STAGE must be 0..4
#endif
}
