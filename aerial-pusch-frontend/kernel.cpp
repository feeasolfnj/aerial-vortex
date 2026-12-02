/* SPDX-License-Identifier: Apache-2.0
 * Fixed 50-RB, type-1 DMRS port 0, 1Rx/1 layer, static CP-OFDM channel.
 * Aerial ch_est/ch_est.cu 4-PRB WFreq4/ShiftSeq4/UnShiftSeq4 window path;
 * pusch_noise_intf_est residual-power reduction; portable Gold32 and 16QAM.
 */
#include <vx_spawn2.h>
#include "args.h"
constexpr unsigned F=600,RE=6900,LLR=27600,GW=(LLR+31)/32,CARRIER=1272,SYM=13,NP=300;
constexpr float QPSK=.7071068f,QAM=.31622776601683794f,DEF_R=3981.071705534973f;
struct IQ{float r,i;};
static inline IQ cmul(IQ x,IQ y){return {x.r*y.r-x.i*y.i,x.r*y.i+x.i*y.r};}
static inline IQ conj(IQ x){return {x.r,-x.i};}
static inline uint32_t bits(float f){return __builtin_bit_cast(uint32_t,f);}
static inline float fp(uint32_t u){return __builtin_bit_cast(float,u);}
static inline uint16_t to_half(float f){
    uint32_t x=bits(f),s=(x>>16)&0x8000u,e=(x>>23)&255u,m=x&0x7fffffu;
    if(e==255)return uint16_t(s|0x7c00u|(m?0x0200u:0u));int p=int(e)-112;
    if(p>=31)return uint16_t(s|0x7c00u);
    if(p<=0){if(p< -10)return uint16_t(s);m|=0x800000u;unsigned d=14-p;uint32_t v=m>>d,t=m&((1u<<d)-1),h=1u<<(d-1);v+=(t>h||(t==h&&(v&1)));return uint16_t(s|v);}
    uint32_t v=m>>13,t=m&0x1fffu;v+=(t>0x1000u||(t==0x1000u&&(v&1)));return uint16_t(s|((uint32_t(p)<<10)+v));
}
static inline float from_half(uint16_t h){uint32_t s=uint32_t(h&0x8000)<<16,e=(h>>10)&31,m=h&1023;
    if(e==31)return fp(s|0x7f800000u|(m<<13));if(e)return fp(s|((e+112)<<23)|(m<<13));if(!m)return fp(s);
    int p=-14;while(!(m&1024)){m<<=1;--p;}return fp(s|(uint32_t(p+127)<<23)|((m&1023)<<13));}
static inline IQ read_half(uint32_t x){return {from_half(uint16_t(x)),from_half(uint16_t(x>>16))};}
static inline uint32_t write_half(IQ x){return uint32_t(to_half(x.r))|(uint32_t(to_half(x.i))<<16);}
static inline uint32_t rev32(uint32_t x){x=((x&0x55555555u)<<1)|((x>>1)&0x55555555u);x=((x&0x33333333u)<<2)|((x>>2)&0x33333333u);x=((x&0x0f0f0f0fu)<<4)|((x>>4)&0x0f0f0f0fu);x=((x&0xff00ffu)<<8)|((x>>8)&0xff00ffu);return (x<<16)|(x>>16);}
static inline uint32_t gold32(uint32_t seed,uint32_t a,uint32_t b){
    uint32_t s=rev32(seed)>>1;s^=(s>>30)^(s>>29)^(s>>28);uint32_t prod=0;
    for(unsigned i=0;i<31;++i){prod^=(0u-(s&1u))&b;b=(b<<1)^((0u-((b>>30)&1))&0x8000000fu);s>>=1;}
    uint32_t v=prod,seq=((rev32(v)>>1)&0x0fffffffu)|(((v&4u)<<26)^((v&0x40000000u)>>2))|(((v&2u)<<28)^((v&0x40000000u)>>1)^(v&0x20000000u))|(((v&1u)<<30)^(v&0x40000000u)^((v&0x20000000u)<<1)^((v&0x10000000u)<<2));
    return a^(seq|(((seq^(seq>>1)^(seq>>2)^(seq>>3))&1u)<<31));
}
static inline unsigned dmrs_pos(unsigned j){return j*5;}
static inline bool is_dmrs(unsigned s){return s==0||s==5||s==10;}
static inline unsigned data_pos(unsigned s,unsigned f){unsigned prior=(s>0)+(s>5)+(s>10);return s*F-300*prior+(is_dmrs(s)?f/2:f);}

__kernel void kernel_main(frontend_args_t* __UNIFORM__ a){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
#if FRONT_STAGE==0
    // 38.211/Aerial DMRS cinit and Gold LUT: 19 words per DMRS symbol.
    unsigned nword=(2*NP+31)/32;if(i>=3*nword)return;
    unsigned t=i/nword,w=i%nword,s=dmrs_pos(t);
    uint32_t ci=((1u<<17)*(14*a->slot+s+1)*(2*a->dmrs_id+1)+2*a->dmrs_id+a->scid)&0x7fffffffu;
    auto lut=reinterpret_cast<const uint32_t*>(a->p0);auto dmrs=reinterpret_cast<IQ*>(a->p1);
    unsigned seq=gold32(ci,lut[2*w],lut[2*w+1]);
    for(unsigned j=0;j<16&&w*16+j<NP;++j)dmrs[t*NP+w*16+j]={((seq>>(2*j))&1)?-QPSK:QPSK,((seq>>(2*j+1))&1)?-QPSK:QPSK};
#elif FRONT_STAGE==1
    // Data bit scrambling. Standard Gold sequence, one 32-bit word/thread.
    if(i>=GW)return;auto data=reinterpret_cast<const uint32_t*>(a->p0);auto lut=reinterpret_cast<const uint32_t*>(a->p1);auto out=reinterpret_cast<uint32_t*>(a->p2);
    uint32_t v=data[i]^gold32(a->data_cinit,lut[2*i],lut[2*i+1]);if(i==GW-1)v&=0xffffu;out[i]=v;
#elif FRONT_STAGE==2
    // Map data and type-1 port0 DMRS into the frequency-domain grid.
    if(i>=SYM*F)return;unsigned s=i/F,f=i%F;auto dmrs=reinterpret_cast<const IQ*>(a->p0);auto data=reinterpret_cast<const uint32_t*>(a->p1);auto out=reinterpret_cast<IQ*>(a->p2);
    if(is_dmrs(s)&&!(f&1u))out[i]=dmrs[(s/5)*NP+f/2];
    else {unsigned p=4*data_pos(s,f),v=(data[p/32]>>(p%32))&15u;out[i]={(v&1?-1:1)*(v&4?3:1)*QAM,(v&2?-1:1)*(v&8?3:1)*QAM};}
#elif FRONT_STAGE==3
    // Static SISO frequency-domain link simulator Y=H*X+N, store FP16 IQ.
    if(i>=14*CARRIER)return;unsigned s=i/CARRIER,f=i%CARRIER;auto rx=reinterpret_cast<uint32_t*>(a->p3);
    if(s>=SYM||f>=F){rx[i]=0;return;}
    auto tx=reinterpret_cast<const IQ*>(a->p0);auto h=reinterpret_cast<const IQ*>(a->p1);auto n=reinterpret_cast<const IQ*>(a->p2);
    IQ y=cmul(h[f],tx[s*F+f]);y.r+=n[s*F+f].r;y.i+=n[s*F+f].i;rx[i]=write_half(y);
#elif FRONT_STAGE==4
    // LS by multiplying each received pilot with conjugate reference; average
    // three DMRS estimates for the static-channel single-HEst receive path.
    if(i>=NP)return;auto rx=reinterpret_cast<const uint32_t*>(a->p0);auto dmrs=reinterpret_cast<const IQ*>(a->p1);auto ls=reinterpret_cast<IQ*>(a->p2);
    IQ sum{0,0};for(unsigned t=0;t<3;++t){IQ y=read_half(rx[dmrs_pos(t)*CARRIER+2*i]);IQ v=cmul(y,conj(dmrs[t*NP+i]));sum.r+=v.r;sum.i+=v.i;}
    ls[i]={sum.r/3.0f,sum.i/3.0f};
#elif FRONT_STAGE==5
    // Aerial legacy windowed frequency interpolation, 4 input PRBs / 2 output.
    if(i>=F)return;unsigned cluster=i/24,u=i%24;
    unsigned start=cluster==0?0:(cluster==24?46:2*cluster-1),filt=cluster==0?1:(cluster==24?2:0);
    unsigned local=u+(cluster==0?0:(cluster==24?24:12));
    auto ls=reinterpret_cast<const IQ*>(a->p0);auto coef=reinterpret_cast<const float*>(a->p1);auto shift=reinterpret_cast<const IQ*>(a->p2);auto unshift=reinterpret_cast<const IQ*>(a->p3);auto out=reinterpret_cast<IQ*>(a->p4);
    IQ v{0,0};unsigned col=u+1; // DMRS grid0 filter column shift is 1.
    for(unsigned j=0;j<24;++j){IQ q=cmul(ls[start*6+j],shift[j]);float w=coef[(filt*24+j)*25+col];v.r+=q.r*w;v.i+=q.i*w;}
    IQ result=cmul(v,unshift[local+1]);out[i]={result.r*1.414213562373095f,result.i*1.414213562373095f};
#elif FRONT_STAGE==6
    // SISO reduction of Aerial residual covariance: Ypilot-Hest*DMRS.
    unsigned tid=threadIdx.x;auto rx=reinterpret_cast<const uint32_t*>(a->p0);auto dmrs=reinterpret_cast<const IQ*>(a->p1);auto h=reinterpret_cast<const IQ*>(a->p2);auto out=reinterpret_cast<float*>(a->p3);
    float sum=0;for(unsigned p=tid;p<3*NP;p+=blockDim.x){unsigned t=p/NP,j=p%NP;IQ y=read_half(rx[dmrs_pos(t)*CARRIER+2*j]);IQ e=cmul(h[2*j],dmrs[p]);float dr=y.r-e.r,di=y.i-e.i;sum+=dr*dr+di*di;}
    auto scratch=reinterpret_cast<float*>(__local_mem());scratch[tid]=sum;__syncthreads();
    for(unsigned d=blockDim.x/2;d;d>>=1){if(tid<d)scratch[tid]+=scratch[tid+d];__syncthreads();}
    if(!tid){float var=scratch[0]/(3*NP);out[0]=var;float inv=var>0?1.0f/var:DEF_R;out[1]=inv<DEF_R?inv:DEF_R;}
#else
#error FRONT_STAGE must be 0..6
#endif
}
