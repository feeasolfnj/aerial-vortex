/* SPDX-License-Identifier: Apache-2.0
 * Aerial CSI-RS TX/RX and SRS TX/RX, Vortex native device implementation.
 * The CSI-RS descriptor represents the original 18-row table; SRS Rx is
 * specialized to the notebook's one-port, 272RB, comb2, 4PRB filter blocks.
 */
#include <vx_spawn2.h>
#include <math.h>
#include "args.h"

constexpr unsigned NS=14, GOLD_WORDS=52, SRS_N=1632, SRS_BLOCK=24, SRS_RB_GROUPS=136, SRS_BLOCKS=68;
constexpr float PI=3.14159265358979323846f, SQH=.7071067811865475244f;
static inline IQ add(IQ a,IQ b){return {a.r+b.r,a.i+b.i};}
static inline IQ scale(IQ a,float v){return {a.r*v,a.i*v};}
static inline IQ conjmul(IQ a,IQ b){return {a.r*b.r+a.i*b.i,a.i*b.r-a.r*b.i};}
static inline IQ mul(IQ a,IQ b){return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};}
static inline IQ phase(float v){return {cosf(v),sinf(v)};}
static inline uint32_t rev32(uint32_t x){
    x=((x&0x55555555u)<<1)|((x>>1)&0x55555555u);x=((x&0x33333333u)<<2)|((x>>2)&0x33333333u);
    x=((x&0x0f0f0f0fu)<<4)|((x>>4)&0x0f0f0f0fu);x=((x&0xff00ffu)<<8)|((x>>8)&0xff00ffu);return (x<<16)|(x>>16);
}
// Same Gold LUT recurrence as the independently verified PUSCH port.
static inline uint32_t gold32(uint32_t seed,uint32_t a,uint32_t b){
    uint32_t s=rev32(seed)>>1;s^=(s>>30)^(s>>29)^(s>>28);uint32_t p=0;
    for(unsigned j=0;j<31;++j){p^=(0u-(s&1u))&b;b=(b<<1)^((0u-((b>>30)&1))&0x8000000fu);s>>=1;}
    uint32_t v=((rev32(p)>>1)&0x0fffffffu)|(((p&4u)<<26)^((p&0x40000000u)>>2))|(((p&2u)<<28)^((p&0x40000000u)>>1)^(p&0x20000000u))|(((p&1u)<<30)^(p&0x40000000u)^((p&0x20000000u)<<1)^((p&0x10000000u)<<2));
    return a^(v|(((v^(v>>1)^(v>>2)^(v>>3))&1u)<<31));
}
static inline IQ csi_pilot(const uint32_t* gold,const PilotTerm& t,float beta){
    uint32_t v=gold[t.sym*GOLD_WORDS+t.m/16]>>(2*(t.m%16));
    float f=SQH*beta*t.sign;return {(v&1)?-f:f,(v&2)?-f:f};
}
__kernel void kernel_main(arg_t* __UNIFORM__ a){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;auto p=a->p;
#if STAGE==0
    // CSI-RS Gold generation, one 32-bit word per thread.
    if(i>=NS*GOLD_WORDS)return;
    unsigned sym=i/GOLD_WORDS,w=i%GOLD_WORDS;
    auto lut=reinterpret_cast<const uint32_t*>(p[0]);auto out=reinterpret_cast<uint32_t*>(p[1]);
    uint32_t seed=((1u<<10)*(14*a->slot+sym+1)*(2*a->identity+1)+a->identity)&0x7fffffffu;
    out[i]=gold32(seed,lut[2*w],lut[2*w+1]);
#elif STAGE==1
    // Each thread drives one port/PRB (or row-1 output RE) and its CDM terms.
    if(i>=a->n)return;auto plans=reinterpret_cast<const PilotPlan*>(p[0]);
    auto gold=reinterpret_cast<const uint32_t*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);auto& e=plans[i];
    for(unsigned j=0;j<e.count;++j){auto& t=e.t[j];out[(e.port*NS+t.sym)*a->nsc+t.sc]=csi_pilot(gold,t,a->beta);}
#elif STAGE==2
    // CSI-RS LS extraction and orthogonal cover-code despreading.
    if(i>=a->n*a->nant)return;unsigned rx=i/a->n;
    auto plans=reinterpret_cast<const PilotPlan*>(p[0]);auto gold=reinterpret_cast<const uint32_t*>(p[1]);
    auto in=reinterpret_cast<const IQ*>(p[2]);auto out=reinterpret_cast<IQ*>(p[3]);auto& e=plans[i%a->n];IQ z{0,0};
    for(unsigned j=0;j<e.count;++j){auto& t=e.t[j];z=add(z,conjmul(in[(rx*NS+t.sym)*a->nsc+t.sc],csi_pilot(gold,t,1.f/a->beta)));}
    out[(rx*a->ports+e.port)*a->rows_out+e.out_rb]=scale(z,1.f/e.count);
#elif STAGE==3
    // Native Zadoff-Chu generation. Reduce the integer phase modulo 2N_ZC
    // before evaluating sin/cos for numerical stability at long SRS lengths.
    unsigned n=i*8;if(n>=SRS_N)return;auto seq=reinterpret_cast<IQ*>(p[0]);
    unsigned m=n%a->prime;unsigned phi=((a->root*m)%(2*a->prime)*(m+1))%(2*a->prime);
    // ZC phase is quadratic in n. Generate an eight-element chunk by
    // advancing a rotating first difference; no per-pilot sin/cos calls.
    IQ x=phase(-PI*float(phi)/float(a->prime));
    IQ d=phase(-2*PI*float((a->root*(m+1))%a->prime)/float(a->prime));
    IQ step=phase(-2*PI*float(a->root)/float(a->prime));
    for(unsigned k=0;k<8&&n+k<SRS_N;++k){seq[n+k]=x;x=mul(x,d);d=mul(d,step);}
#elif STAGE==4
    if(i>=SRS_N)return;auto seq=reinterpret_cast<const IQ*>(p[0]);auto out=reinterpret_cast<IQ*>(p[1]);
    out[a->symbol*a->nsc+2*i+a->comb_offset]=seq[i];
#elif STAGE==5
    // Remove ZC cover code, one input per antenna/pilot position.
    if(i>=SRS_N*a->nant)return;unsigned r=i/SRS_N,n=i%SRS_N;
    auto seq=reinterpret_cast<const IQ*>(p[0]);auto in=reinterpret_cast<const IQ*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);
    out[i]=conjmul(in[r*a->nsc+2*n+a->comb_offset],seq[n]);
#elif STAGE==6
    // Apply Aerial's 24x24 wide MMSE filter, one output per antenna/pilot.
    if(i>=SRS_N*a->nant)return;unsigned row=(i%SRS_N)%SRS_BLOCK,base=i-row;
    auto in=reinterpret_cast<const IQ*>(p[0]);auto w=reinterpret_cast<const IQ*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);IQ z{0,0};
    for(unsigned j=0;j<SRS_BLOCK;++j)z=add(z,mul(w[row*SRS_BLOCK+j],in[base+j]));out[i]=z;
#elif STAGE==7
    // Delay estimate from adjacent-subcarrier correlation across all Rx
    // antennas in one four-PRB block (same direction as cuPHY's complex_conjmul).
    if(i>=SRS_BLOCKS)return;auto wide=reinterpret_cast<const IQ*>(p[0]);auto corr=reinterpret_cast<IQ*>(p[1]);auto rotation=reinterpret_cast<IQ*>(p[2]);
    IQ z{0,0};for(unsigned r=0;r<a->nant;++r){unsigned base=r*SRS_N+i*SRS_BLOCK;
        for(unsigned k=0;k+1<SRS_BLOCK;++k)z=add(z,conjmul(wide[base+k+1],wide[base+k]));}
    corr[i]=scale(z,1.f/(a->nant*(SRS_BLOCK-1)));
    IQ d=phase(-atan2f(z.i,z.r)),v{1,0};
    // Same phase correction for every output/antenna within this block;
    // compute once, then reuse as in Aerial's precomputed phase LUT.
    for(unsigned j=0;j<SRS_BLOCK;++j){rotation[i*SRS_BLOCK+j]=v;v=mul(v,d);}
#elif STAGE==8
    // Delay-compensated input, original narrow MMSE coefficients.
    if(i>=SRS_N*a->nant)return;unsigned n=i%SRS_N,row=n%SRS_BLOCK,base=i-row,b=n/SRS_BLOCK;
    auto in=reinterpret_cast<const IQ*>(p[0]);auto w=reinterpret_cast<const IQ*>(p[1]);auto rot=reinterpret_cast<const IQ*>(p[2]);auto out=reinterpret_cast<IQ*>(p[3]);IQ z{0,0};
    for(unsigned j=0;j<SRS_BLOCK;++j){IQ x=mul(in[base+j],rot[b*SRS_BLOCK+j]);z=add(z,mul(w[row*SRS_BLOCK+j],x));}out[i]=z;
#elif STAGE==9
    // Average 12 pilot positions (two PRBs) and calculate residual metrics.
    if(i>=SRS_RB_GROUPS*a->nant)return;unsigned r=i/SRS_RB_GROUPS,g=i%SRS_RB_GROUPS,base=r*SRS_N+12*g;
    auto in=reinterpret_cast<const IQ*>(p[0]);auto h=reinterpret_cast<const IQ*>(p[1]);auto rot=reinterpret_cast<const IQ*>(p[2]);auto out=reinterpret_cast<IQ*>(p[3]);auto energy=reinterpret_cast<IQ*>(p[4]);
    IQ z{0,0};float sig=0,noise=0;
    for(unsigned j=0;j<12;++j){IQ v=h[base+j];z=add(z,v);sig+=v.r*v.r+v.i*v.i;IQ pred=conjmul(v,rot[12*g+j]);IQ e={in[base+j].r-pred.r,in[base+j].i-pred.i};noise+=e.r*e.r+e.i*e.i;}
    out[i]=scale(z,1.f/12);energy[i]={sig/12,noise/12};
#else
#error STAGE must be 0..9
#endif
}
