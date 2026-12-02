/* SPDX-License-Identifier: Apache-2.0
 * Profile-generated official notebook specialization: 1Tx/2Rx, MCS table0,
 * one DMRS symbol at 2, CDM2, data symbols 3..13, RV0..3.
 * Aerial sparse graph and cyclic parity encoding, WFreq/WFreq4 estimator,
 * portable Gold32, diagonal-noise weighted single-layer equalization,
 * FP32 layered normalized min-sum. No CUDA instructions/runtime.
 */
#include <vx_spawn2.h>
#include "args.h"
#include "../aerial-vortex-measurement/aerial_metrics.h"
#include "profile.h"
#ifdef VORTEX_MIMO_LAYER_CODEWORD
// 38.212 CB allocation is in groups of Qm*num_layers coded bits. RE in
// the generated coding profile counts layer-symbols, not physical tones.
constexpr unsigned CODE_LAYERS=LAYERS;
#else
constexpr unsigned CODE_LAYERS=1;
#endif
static_assert(RE%CODE_LAYERS==0&&G==RE*QM,"invalid codeword geometry");
constexpr unsigned PHY_RE=RE/CODE_LAYERS,STEP_E=QM*CODE_LAYERS;
constexpr unsigned GW=(G+31)/32,USABLE=(N-2)*Z-(K-KP),NLO=CB-(PHY_RE%CB),ELO=STEP_E*(PHY_RE/CB),EHI=ELO+STEP_E;
constexpr unsigned FIN=FILTER_IN*6,FOUT=FIN,FW=FIN+1;
constexpr unsigned TILE=W<=1?1:W<=2?2:W<=4?4:W<=8?8:16;
constexpr uint32_t MASK=(1u<<TBCRC)-1, POLY=TBCRC==16?0x1021u:0x864cfbu;
constexpr float SQRT2=1.414213562373095f,IQPSK=.707106781186547f;
struct IQ{float r,i;};
static inline IQ mul(IQ x,IQ y){return {x.r*y.r-x.i*y.i,x.r*y.i+x.i*y.r};}
static inline uint8_t rev8(uint8_t x){x=((x&0x55)<<1)|((x>>1)&0x55);x=((x&0x33)<<2)|((x>>2)&0x33);return uint8_t((x<<4)|(x>>4));}
static inline uint32_t rev32(uint32_t x){x=((x&0x55555555u)<<1)|((x>>1)&0x55555555u);x=((x&0x33333333u)<<2)|((x>>2)&0x33333333u);x=((x&0x0f0f0f0fu)<<4)|((x>>4)&0x0f0f0f0fu);x=((x&0xff00ffu)<<8)|((x>>8)&0xff00ffu);return (x<<16)|(x>>16);}
static inline uint32_t gold(uint32_t seed,uint32_t a,uint32_t b){uint32_t s=rev32(seed)>>1;s^=(s>>30)^(s>>29)^(s>>28);uint32_t p=0;for(unsigned j=0;j<31;++j){p^=(0u-(s&1u))&b;b=(b<<1)^((0u-((b>>30)&1))&0x8000000fu);s>>=1;}uint32_t v=((rev32(p)>>1)&0x0fffffffu)|(((p&4u)<<26)^((p&0x40000000u)>>2))|(((p&2u)<<28)^((p&0x40000000u)>>1)^(p&0x20000000u))|(((p&1u)<<30)^(p&0x40000000u)^((p&0x20000000u)<<1)^((p&0x10000000u)<<2));return a^(v|(((v^(v>>1)^(v>>2)^(v>>3))&1u)<<31));}
static inline float half(uint16_t h){uint32_t s=uint32_t(h&0x8000u)<<16,e=(h>>10)&31,m=h&1023;if(e==31)return __builtin_bit_cast(float,s|0x7f800000u|(m<<13));if(e)return __builtin_bit_cast(float,s|((e+112)<<23)|(m<<13));if(!m)return __builtin_bit_cast(float,s);int p=-14;while(!(m&1024)){m<<=1;--p;}return __builtin_bit_cast(float,s|(uint32_t(p+127)<<23)|((m&1023)<<13));}
static inline IQ hread(uint32_t v){return {half(v&65535),half(v>>16)};}
static inline float clamp(float v,float c){return v>c?c:v< -c?-c:v;}
static inline unsigned rv_start(unsigned rv){unsigned k=rv==0?0:BG==1?(rv==1?17:rv==2?33:56)*Z:(rv==1?13:rv==2?25:43)*Z;return k<KP-2*Z?k:k<K-2*Z?KP-2*Z:k-(K-KP);}
static inline unsigned phys(unsigned p,unsigned start){p=(p+start)%USABLE;unsigned v=p+2*Z;return v>=KP?v+(K-KP):v;}
static inline unsigned vi(unsigned t,unsigned s,unsigned c){return c*Z+(t+s>=Z?t+s-Z:t+s);}
static inline unsigned cb_e(unsigned b){return b<NLO?ELO:EHI;}
static inline unsigned cb_offset(unsigned b){return b<NLO?b*ELO:NLO*ELO+(b-NLO)*EHI;}
static inline unsigned bit(const uint32_t* p,unsigned pos){unsigned t=pos%Z;return (p[(pos/Z)*W+t/32]>>(t%32))&1u;}
static inline uint32_t rotated(const uint32_t* x,unsigned s,unsigned w){
    if constexpr(Z%32==0){unsigned l=(w+s/32)%W,h=(l+1)%W,r=s&31;return r?(x[l]>>r)|(x[h]<<(32-r)):x[l];}
    else {unsigned pos=(32*w+s)%Z,end=Z-32*w;uint32_t v=0;for(unsigned t=0;t<32&&t<end;++t){v|=((x[pos/32]>>(pos%32))&1u)<<t;if(++pos==Z)pos=0;}return v;}
}
template<unsigned Base,bool Acc>static inline void rowmult(unsigned first,unsigned last,const uint32_t* in,uint32_t* out,const uint32_t* t){auto rows=t,cols=t+M+1,sh=cols+NNZ;for(unsigned i=Base*W+threadIdx.x;i<M*W;i+=blockDim.x){unsigned r=i/W,lane=i%W;uint32_t v=0;for(unsigned e=rows[r];e<rows[r+1];++e)if(cols[e]>=first&&cols[e]<last)v^=rotated(in+(cols[e]-first)*W,sh[e],lane);out[i]=Acc?out[i]^v:v;}__syncthreads();}
static inline uint32_t crc_bit(uint32_t x,unsigned b,unsigned l,uint32_t poly){return ((x<<1)&((1u<<l)-1))^((((x>>(l-1))^b)&1)?poly:0u);}
static inline unsigned tb_bit(const uint8_t* in,uint32_t crc,unsigned pos){return pos<A?(in[pos/8]>>(7-pos%8))&1u:(crc>>(TBCRC-1-(pos-A)))&1u;}
static inline unsigned hard_tb_bit(const uint8_t* in,unsigned pos){return in[(pos/DATA)*N*Z+pos%DATA];}
__kernel void kernel_main(arg_t* __UNIFORM__ a){unsigned tid=threadIdx.x,nt=blockDim.x,i=blockIdx.x*nt+tid;auto p=a->p;
#if STAGE==0
    auto in=reinterpret_cast<const uint8_t*>(p[0]);auto out=reinterpret_cast<uint32_t*>(p[1]);auto tab=reinterpret_cast<const uint32_t*>(p[2]);auto scratch=reinterpret_cast<uint32_t*>(__local_mem());
    unsigned b=blockIdx.x;out+=b*KB*W;
    if(!tid){uint32_t r=0;for(unsigned j=0;j<A/8;++j)r=((r<<8)&MASK)^tab[(r>>(TBCRC-8))^in[j]];scratch[0]=r;uint32_t q=0;if constexpr(CB>1)for(unsigned j=0;j<DATA;++j)q=crc_bit(q,tb_bit(in,r,b*DATA+j),24,0x800063);scratch[1]=q;}__syncthreads();uint32_t r=scratch[0],q=scratch[1];
    for(unsigned w=tid;w<KB*W;w+=nt){uint32_t v=0;unsigned c=w/W,t=(w%W)*32;for(unsigned j=0;j<32&&t+j<Z;++j){unsigned pos=c*Z+t+j,bit0=0;if(pos<DATA)bit0=tb_bit(in,r,b*DATA+pos);else if constexpr(CB>1){if(pos<KP)bit0=(q>>(23-(pos-DATA)))&1;}v|=bit0<<j;}out[w]=v;}
#elif STAGE==1
    if(i>=CB*N*W)return;auto in=reinterpret_cast<const uint32_t*>(p[0])+(i/(N*W))*KB*W;auto out=reinterpret_cast<uint32_t*>(p[1]);auto table=reinterpret_cast<const uint32_t*>(p[2]);auto cols=table+M+1,sh=cols+NNZ;unsigned j=i%(N*W),c=j/W,w=j%W;
    if(c<KB){out[i]=in[j];return;}unsigned r=c-KB;uint32_t v=0;for(unsigned e=table[r];e<table[r+1];++e)if(cols[e]<KB)v^=rotated(in+cols[e]*W,sh[e],w);out[i]=v;
#elif STAGE==2
#ifdef VORTEX_PUSCH_UCI_UNSCRAMBLED
    // In the UCI path the final SCH length is decided after CSI Part 1.
    // The otherwise-unused bank field is a runtime G, not a HARQ bank.
    const unsigned gd=a->bank,re=gd/STEP_E,nlo=CB-(re%CB),elo=STEP_E*(re/CB),ehi=elo+STEP_E,gw=(gd+31)/32;
#else
    constexpr unsigned gd=G,nlo=NLO,elo=ELO,ehi=EHI,gw=GW;
#endif
    if(i>=gw)return;auto in=reinterpret_cast<const uint32_t*>(p[0]);auto lut=reinterpret_cast<const uint32_t*>(p[1]);auto out=reinterpret_cast<uint32_t*>(p[2]);uint32_t v=0;
    // Keep the SIMT word loop at exactly 32 iterations, including the tail.
    // Clamp the unused positions to a valid bit and mask padding afterwards.
    unsigned start=rv_start(a->rv);for(unsigned j=0;j<32;++j){unsigned u=i*32+j;u=u<gd?u:gd-1;unsigned b=u<nlo*elo?u/elo:nlo+(u-nlo*elo)/ehi,off=b<nlo?b*elo:nlo*elo+(b-nlo)*ehi,e=b<nlo?elo:ehi,local=u-off,k=(local%QM)*(e/QM)+local/QM,x=phys(k,start);v|=bit(in+b*N*W,x)<<j;}
#ifndef VORTEX_PUSCH_UCI_UNSCRAMBLED
    uint32_t g=gold((a->rnti<<15)+a->data_id,lut[2*i],lut[2*i+1]);v^=g;
#endif
    if(gd%32&&i==gw-1)v&=(1u<<(gd%32))-1;out[i]=v;
#elif STAGE==3
    if(i>=(NP+15)/16)return;auto lut=reinterpret_cast<const uint32_t*>(p[0]);auto out=reinterpret_cast<IQ*>(p[1]);uint32_t ci=((1u<<17)*(14*a->slot+3)*(2*a->dmrs_id+1)+2*a->dmrs_id+a->scid)&0x7fffffffu;uint32_t g=gold(ci,lut[2*i],lut[2*i+1]);
    for(unsigned j=0;j<16&&i*16+j<NP;++j)out[i*16+j]={(g>>(2*j)&1)?-1.f:1.f,(g>>(2*j+1)&1)?-1.f:1.f};
#elif STAGE==4
    if(i>=NS*CARRIER)return;unsigned s=i/CARRIER,f=i%CARRIER;auto dm=reinterpret_cast<const IQ*>(p[0]);auto bits=reinterpret_cast<const uint32_t*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);IQ x{0,0};
    if(f<F&&s==2&&!(f&1))x=dm[f/2];else if(f<F&&s>=3){unsigned m=QM*((s-3)*F+f),mi=0,mq=0;for(unsigned j=0;j<QM/2;++j){unsigned t=m+2*j;mi|=((bits[t/32]>>(t%32))&1u)<<j;++t;mq|=((bits[t/32]>>(t%32))&1u)<<j;}x={AMP_TX[mi],AMP_TX[mq]};}out[i]=x;
#elif STAGE==5
    if(i>=NR*NP)return;unsigned r=i/NP,f=i%NP;auto rx=reinterpret_cast<const uint32_t*>(p[0]);auto dm=reinterpret_cast<const IQ*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);IQ y=hread(rx[(r*NS+2)*F+2*f]),z=dm[f];out[i]=mul(y,{z.r*IQPSK,-z.i*IQPSK});
#elif STAGE==6
    if(i>=NR*F)return;constexpr unsigned PRB_OUT=FILTER_IN/2;unsigned r=i/F,f=i%F,k=f/FOUT,u=f%FOUT,last=(RB+PRB_OUT-1)/PRB_OUT-1,base=k==0?0:k==last?RB-FILTER_IN:PRB_OUT*k-PRB_OUT/2,filter=k==0?1:k==last?2:0,off=k==0?0:k==last?FOUT:FOUT/2;if(k==last&&(RB%2))u+=12;
    auto ls=reinterpret_cast<const IQ*>(p[0])+r*NP;auto w=reinterpret_cast<const float*>(p[1]);auto s=reinterpret_cast<const IQ*>(p[2]);auto us=reinterpret_cast<const IQ*>(p[3]);auto out=reinterpret_cast<IQ*>(p[4]);IQ v{0,0};
    for(unsigned j=0;j<FIN;++j){IQ x=mul(ls[base*6+j],s[j]);float y=w[(filter*FIN+j)*FW+u+1];v.r+=x.r*y;v.i+=x.i*y;}out[i]=mul(v,us[off+u+1]);
#elif STAGE==7
    unsigned r=blockIdx.x;auto rx=reinterpret_cast<const uint32_t*>(p[0]);auto dm=reinterpret_cast<const IQ*>(p[1]);auto h=reinterpret_cast<const IQ*>(p[2]);auto out=reinterpret_cast<float*>(p[3]);float v=0;
    for(unsigned f=tid;f<F;f+=nt){IQ y=hread(rx[(r*NS+2)*F+f]),z{0,0};if(!(f&1))z=mul(h[r*F+f],dm[f/2]);float dr=y.r-z.r,di=y.i-z.i;v+=dr*dr+di*di;}auto q=reinterpret_cast<float*>(__local_mem());q[tid]=v;__syncthreads();for(unsigned d=nt/2;d;d>>=1){if(tid<d)q[tid]+=q[tid+d];__syncthreads();}if(!tid){float n=q[0]/F;out[r]=n;out[NR+r]=1.f/(n<.00025f?.00025f:n);}
#elif STAGE==8
    if(i>=RE)return;unsigned s=3+i/F,f=i%F;auto rx=reinterpret_cast<const uint32_t*>(p[0]);auto h=reinterpret_cast<const IQ*>(p[1]);auto n=reinterpret_cast<const float*>(p[2]);auto out=reinterpret_cast<float*>(p[3]);IQ v{0,0};
    // For a single transmitted layer, noise-diagonal MMSE with unbiased
    // QPSK soft metrics reduces to the weighted matched-filter statistic.
    float gain=0;for(unsigned r=0;r<NR;++r){IQ x=h[r*F+f],y=hread(rx[(r*NS+s)*F+f]);IQ z=mul({x.r,-x.i},y);v.r+=z.r*n[NR+r];v.i+=z.i*n[NR+r];if constexpr(QM>2)gain+=(x.r*x.r+x.i*x.i)*n[NR+r];}
    if constexpr(QM==2){out[2*i]=2*SQRT2*v.r;out[2*i+1]=2*SQRT2*v.i;}
    else {for(unsigned axis=0;axis<2;++axis){float obs=axis?v.i:v.r;float low[QM/2],high[QM/2];for(unsigned j=0;j<QM/2;++j)low[j]=high[j]=1e30f;for(unsigned c=0;c<(1u<<(QM/2));++c){float x=AMP_RX[c],d=gain*x*x-2*obs*x;for(unsigned j=0;j<QM/2;++j){float& m=(c&(1u<<j))?high[j]:low[j];if(d<m)m=d;}}for(unsigned j=0;j<QM/2;++j)out[QM*i+2*j+axis]=high[j]-low[j];}}
#elif STAGE==9
    if(i>=GW)return;auto in=reinterpret_cast<const float*>(p[0]);auto lut=reinterpret_cast<const uint32_t*>(p[1]);auto out=reinterpret_cast<float*>(p[2]);uint32_t g=gold((a->rnti<<15)+a->data_id,lut[2*i],lut[2*i+1]);for(unsigned j=0;j<32;++j){unsigned k=i*32+j;if(k<G)out[k]=(g>>j&1)?-in[k]:in[k];}
#elif STAGE==10
#ifdef VORTEX_PUSCH_UCI_UNSCRAMBLED
    const unsigned gd=a->bank,re=gd/STEP_E,nlo=CB-(re%CB),elo=STEP_E*(re/CB),ehi=elo+STEP_E;
#else
    constexpr unsigned nlo=NLO,elo=ELO,ehi=EHI;
#endif
    if(i>=CB*N*Z)return;unsigned b=i/(N*Z),local=i%(N*Z),e=b<nlo?elo:ehi,n=e/QM,off=b<nlo?b*elo:nlo*elo+(b-nlo)*ehi;auto in=reinterpret_cast<const float*>(p[0]);auto app=reinterpret_cast<float*>(p[1]);auto soft=reinterpret_cast<float*>(p[2]);float x=0;
    if(local>=KP&&local<K){soft[i]=app[i]=64;return;}else if(local>=2*Z){unsigned v=local-2*Z-(local>=K?K-KP:0);unsigned start=rv_start(a->rv);v=(v+USABLE-start)%USABLE;for(unsigned j=v;j<e;j+=USABLE)x+=in[off+(j%n)*QM+j/n];}
    if(!a->ndi)x+=soft[i];soft[i]=clamp(x,128);app[i]=clamp(x,32);
#elif STAGE==11
    auto app=reinterpret_cast<float*>(p[0]);auto msg=reinterpret_cast<float*>(p[1]);auto rows=reinterpret_cast<const uint32_t*>(p[2]),cols=rows+M+1,sh=cols+NNZ;auto out=reinterpret_cast<uint8_t*>(p[3]);auto stats=reinterpret_cast<uint32_t*>(p[4]);auto scratch=reinterpret_cast<uint32_t*>(__local_mem());
    unsigned b=blockIdx.x;app+=b*N*Z;msg+=b*NNZ*Z;out+=b*N*Z;stats+=2*b;
    for(unsigned j=tid;j<NNZ*Z;j+=nt)msg[j]=0;__syncthreads();unsigned iter=0,syndrome=0;
    for(;iter<a->max_iter;++iter){for(unsigned r=0;r<M;++r){unsigned begin=rows[r],end=rows[r+1];for(unsigned t=tid;t<Z;t+=nt){float m0=1e9f,m1=1e9f;unsigned idx=begin;bool parity=false;
        for(unsigned e=begin;e<end;++e){unsigned v=vi(t,sh[e],cols[e]);float q=(v>=KP&&v<K)?64:app[v]-msg[e*Z+t];float x=q<0?-q:q;parity^=q<0;if(x<m0){m1=m0;m0=x;idx=e;}else if(x<m1)m1=x;}
        for(unsigned e=begin;e<end;++e){unsigned v=vi(t,sh[e],cols[e]);bool filler=v>=KP&&v<K;float q=filler?64:app[v]-msg[e*Z+t];float x=.75f*(e==idx?m1:m0);float r0=(parity^(q<0))?-x:x;msg[e*Z+t]=r0;app[v]=filler?64:clamp(q+r0,64);}}__syncthreads();}
        unsigned bad=0;for(unsigned t=tid;t<Z;t+=nt)for(unsigned r=0;r<M;++r){bool q=false;for(unsigned e=rows[r];e<rows[r+1];++e)q^=app[vi(t,sh[e],cols[e])]<0;bad+=q;}
        scratch[tid]=bad;__syncthreads();for(unsigned d=nt/2;d;d>>=1){if(tid<d)scratch[tid]+=scratch[tid+d];__syncthreads();}syndrome=scratch[0];__syncthreads();if(!syndrome){++iter;break;}}
    for(unsigned j=tid;j<N*Z;j+=nt)out[j]=app[j]<0;if(!tid){stats[0]=iter;stats[1]=syndrome;}
#elif STAGE==12
    auto in=reinterpret_cast<const uint8_t*>(p[0]);auto out=reinterpret_cast<uint8_t*>(p[1]);auto crc=reinterpret_cast<uint32_t*>(p[2]);auto tab=reinterpret_cast<const uint32_t*>(p[3]);
    for(unsigned b=tid;b<A/8;b+=nt){unsigned v=0;for(unsigned j=0;j<8;++j)v=(v<<1)|hard_tb_bit(in,8*b+j);out[b]=v;}
    auto cb_crc=reinterpret_cast<uint32_t*>(__local_mem());for(unsigned b=tid;b<CB;b+=nt){uint32_t c=0;if constexpr(CB>1)for(unsigned j=0;j<KP;++j)c=crc_bit(c,in[b*N*Z+j],24,0x800063);cb_crc[b]=c;}__syncthreads();
    if(!tid){uint32_t c=0;for(unsigned b=0;b<B/8;++b){unsigned v=0;for(unsigned j=0;j<8;++j)v=(v<<1)|hard_tb_bit(in,8*b+j);c=((c<<8)&MASK)^tab[(c>>(TBCRC-8))^v];}for(unsigned b=0;b<CB;++b)c|=cb_crc[b];crc[0]=c;}
#elif STAGE==13
    if(i>=CB*4*W)return;unsigned b=i/(4*W),r=(i/W)%4,w=i%W;auto d=reinterpret_cast<const uint32_t*>(p[0])+(b*N+KB)*W;auto p4=reinterpret_cast<uint32_t*>(p[1]);uint32_t v=0;
    for(unsigned j=0;j<P_COUNT[r];++j)v^=rotated(d+P_ROWS[r][j]*W,P_SHIFTS[r][j],w);p4[i]=v;
#elif STAGE==14
    if(i>=CB*M*W)return;unsigned b=i/(M*W),r=(i/W)%M,w=i%W;auto d=reinterpret_cast<uint32_t*>(p[0])+(b*N+KB)*W;auto p4=reinterpret_cast<const uint32_t*>(p[1])+b*4*W;auto rows=reinterpret_cast<const uint32_t*>(p[2]),cols=rows+M+1,sh=cols+NNZ;
    if(r<4){d[r*W+w]=p4[r*W+w];return;}uint32_t v=d[r*W+w];for(unsigned e=rows[r];e<rows[r+1];++e)if(cols[e]>=KB&&cols[e]<KB+4)v^=rotated(p4+(cols[e]-KB)*W,sh[e],w);d[r*W+w]=v;
#elif STAGE==15
    MetricGeometry g{NR,1,F,0,F,NS,1,1,1,1u<<2};metric_reduce(g,reinterpret_cast<const uint32_t*>(p[0]),reinterpret_cast<const float*>(p[1]),reinterpret_cast<const float*>(p[2]),reinterpret_cast<float*>(p[3]),true);
#elif STAGE==16
    MetricGeometry g{NR,1,F,0,F,NS,1,1,1,1u<<2};auto n=reinterpret_cast<const float*>(p[2]);float sum=0;for(unsigned r=0;r<NR;++r)sum+=n[r];float db=metric_db(sum/NR)+.5f;
    metric_finish(g,reinterpret_cast<const float*>(p[0]),reinterpret_cast<float*>(p[1]),db,db);
#else
#error STAGE 0..16
#endif
}
