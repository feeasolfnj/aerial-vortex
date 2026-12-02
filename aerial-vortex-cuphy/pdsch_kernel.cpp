/* SPDX-License-Identifier: Apache-2.0
 * Native Vortex PDSCH specialization, type1 port 0, CDM1, 50 RB, Qm4.
 * Gold and constellation mapping follow Aerial pdsch_dmrs / modulation_mapper.
 */
#include <vx_spawn2.h>
#include "pdsch_args.h"
constexpr unsigned F=600,CARRIER=1272,NP=300,NS=13,RE=6900;
struct IQ{float r,i;};
static inline uint32_t rev(uint32_t x){x=((x&0x55555555u)<<1)|((x>>1)&0x55555555u);x=((x&0x33333333u)<<2)|((x>>2)&0x33333333u);x=((x&0x0f0f0f0fu)<<4)|((x>>4)&0x0f0f0f0fu);x=((x&0xff00ffu)<<8)|((x>>8)&0xff00ffu);return (x<<16)|(x>>16);}
static inline uint32_t gold(uint32_t seed,uint32_t a,uint32_t b){uint32_t s=rev(seed)>>1;s^=(s>>30)^(s>>29)^(s>>28);uint32_t p=0;for(unsigned i=0;i<31;++i){p^=(0u-(s&1u))&b;b=(b<<1)^((0u-((b>>30)&1))&0x8000000fu);s>>=1;}
    uint32_t seq=((rev(p)>>1)&0x0fffffffu)|(((p&4u)<<26)^((p&0x40000000u)>>2))|(((p&2u)<<28)^((p&0x40000000u)>>1)^(p&0x20000000u))|(((p&1u)<<30)^(p&0x40000000u)^((p&0x20000000u)<<1)^((p&0x10000000u)<<2));return a^(seq|(((seq^(seq>>1)^(seq>>2)^(seq>>3))&1u)<<31));}
static inline uint16_t half(float f){uint32_t x=__builtin_bit_cast(uint32_t,f),s=(x>>16)&0x8000u,e=(x>>23)&255u,m=x&0x7fffffu;if(e==255)return uint16_t(s|0x7c00u|(m?0x0200u:0u));int p=int(e)-112;if(p>=31)return uint16_t(s|0x7c00u);if(p<=0){if(p< -10)return uint16_t(s);m|=0x800000u;unsigned d=14-p;uint32_t v=m>>d,t=m&((1u<<d)-1),h=1u<<(d-1);v+=t>h||(t==h&&(v&1));return uint16_t(s|v);}uint32_t v=m>>13,t=m&0x1fffu;v+=t>0x1000u||(t==0x1000u&&(v&1));return uint16_t(s|((uint32_t(p)<<10)+v));}
static inline unsigned ordinal(unsigned mask,unsigned sym){unsigned count=0;for(unsigned s=0;s<sym;++s)count+=(mask>>s)&1u;return count;}
static inline unsigned dmrs_sym(unsigned mask,unsigned idx){for(unsigned s=0;s<14;++s)if((mask>>s)&1u){if(!idx)return s;--idx;}return 14;}
__kernel void kernel_main(pdsch_vortex_args_t* __UNIFORM__ a){unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
#if PDSCH_STAGE==0
    if(i>=57)return;unsigned t=i/19,w=i%19,s=dmrs_sym(a->mask,t);uint32_t ci=((1u<<17)*(14*a->slot+s+1)*(2*a->dmrs_id+1)+2*a->dmrs_id+a->scid)&0x7fffffffu;
    auto lut=reinterpret_cast<const uint32_t*>(a->p0);auto dst=reinterpret_cast<IQ*>(a->p1);unsigned g=gold(ci,lut[2*w],lut[2*w+1]);float q=.707106781186547f*a->beta_dmrs;
    for(unsigned j=0;j<16&&w*16+j<NP;++j)dst[t*NP+w*16+j]={((g>>(2*j))&1u)?-q:q,((g>>(2*j+1))&1u)?-q:q};
#elif PDSCH_STAGE==1
    // Write only allocated REs. Unscheduled PRBs/symbols preserve the
    // caller's existing grid (PDCCH/CSI-RS and other channels may share it).
    if(i>=a->n_sym*F)return;unsigned rel=i/F,s=a->start_sym+rel,f=i%F;bool dm=(a->mask>>s)&1u;unsigned nprev=ordinal(a->mask,s);IQ x;
    if(dm&&!(f&1u)){auto p=reinterpret_cast<const IQ*>(a->p0);x=p[nprev*NP+f/2];}
    else {auto data=reinterpret_cast<const uint32_t*>(a->p1);unsigned pos=rel*F-NP*nprev+(dm?f/2:f),p=4*pos,v=(data[p/32]>>(p%32))&15u;
        // Same Aerial 16-QAM constellation constants including independent
        // sign and magnitude bits. Qm4 one codeword, no precoding.
        float ir=(v&4u)?0.948683298f:0.316227766f,iq=(v&8u)?0.948683298f:0.316227766f;
        x={(v&1u?-ir:ir)*a->beta_qam,(v&2u?-iq:iq)*a->beta_qam};}
    unsigned dst=s*CARRIER+f;if(a->half_output)reinterpret_cast<uint32_t*>(a->p2)[dst]=uint32_t(half(x.r))|(uint32_t(half(x.i))<<16);
    else reinterpret_cast<IQ*>(a->p2)[dst]=x;
#else
#error PDSCH_STAGE must be 0 or 1
#endif
}
