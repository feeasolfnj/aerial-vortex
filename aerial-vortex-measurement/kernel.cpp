/* OAI benchmark region adapted from OAI Public License 1.1 source:
 * nr_measurements_gNB.c, signal_energy.c, nr_ulsch_demodulation.c,
 * dB_routines.c; see README for exact provenance and scope.
 * Aerial RSSI/RSRP calculation adapted from Apache-2.0 pusch_rssi.cu. */
#include <vx_spawn2.h>
#include "args.h"
#include "aerial_metrics.h"

struct Slice{const uint32_t* x;unsigned n0,n1;const uint32_t* x1;};
static inline Slice slice(const MeasureArg* a,unsigned job){
    auto rx=reinterpret_cast<const uint32_t*>(a->p[0]);auto ch=reinterpret_cast<const uint32_t*>(a->p[1]);auto v=a->v;
    unsigned nr=v[0],layers=v[1],fft=v[2],f=v[5]*12,ns=v[7];
    if(job<nr*layers)return {ch+job*fft,f,0,ch};
    unsigned j=job-nr*layers,r=j/ns,s=v[6]+j%ns,start=(v[9]+v[4]*12)%fft;
    auto row=rx+(r*14+s)*fft;unsigned n0=f<fft-start?f:fft-start;return {row+start,n0,f-n0,row};
}
static inline float power_iq(uint32_t x){int32_t r=int16_t(x&65535),q=int16_t(x>>16);return float(int32_t(uint32_t(r*r)+uint32_t(q*q)));}
static inline uint32_t energy(const float* p,unsigned n){if(!n)return 0;return uint32_t((p[0]+p[1]+p[2]+p[3]+p[4])/float(n));}
// Avoid the RV32 software 64-bit division routine when the numerator fits.
// Retain the exact 64-bit fallback for larger inputs.
static inline uint32_t avg64(uint64_t x,unsigned n){return (x>>32)?uint32_t(x/n):uint32_t(x)/n;}
static inline int db_fixed(uint32_t x,const uint32_t* lut){if(!x)return 0;unsigned s=x>>24?24:x>>16?16:x>>8?8:0;unsigned y=lut[((x>>s)&255)-1]+s/8*lut[255];return y>90?90:y;}
static inline int db_ratio(uint32_t x,uint32_t y,const uint32_t* lut){if(!y)return 127;if(!x)return -128;return x>y?db_fixed(x/y,lut):-db_fixed(y/x,lut);}

__kernel void kernel_main(MeasureArg* __UNIFORM__ a){unsigned i=blockIdx.x*blockDim.x+threadIdx.x;auto p=a->p;auto v=a->v;
#if STAGE==0
    // Four independent lanes preserve the exact source SIMD accumulation order.
    unsigned jobs=v[0]*(v[1]+v[7]);if(i>=jobs*8)return;unsigned j=i/8,piece=(i%8)/4,lane=i%4;auto s=slice(a,j);unsigned n=piece?s.n1:s.n0;auto x=piece?s.x1:s.x;auto out=reinterpret_cast<float*>(p[2])+j*10+5*piece;
    float sum=0;unsigned n4=n&~3u;for(unsigned k=lane;k<n4;k+=4)sum+=power_iq(x[k]);out[lane]=sum;
    if(!lane){float tail=0;for(unsigned k=n4;k<n;++k)tail+=power_iq(x[k]);out[4]=tail;}
#elif STAGE==1
    unsigned jobs=v[0]*(v[1]+v[7]);if(i>=jobs)return;auto s=slice(a,i);auto x=reinterpret_cast<const float*>(p[2])+i*10;auto out=reinterpret_cast<uint32_t*>(p[3]);uint32_t e0=energy(x,s.n0),e1=energy(x+5,s.n1);
    out[i]=s.n1?avg64(uint64_t(e0)*s.n0+uint64_t(e1)*s.n1,s.n0+s.n1):e0;
#elif STAGE==2
    unsigned nr=v[0],layers=v[1],ns=v[7];if(i>=nr)return;auto e=reinterpret_cast<const uint32_t*>(p[0]);auto n0=reinterpret_cast<const uint32_t*>(p[1])+i*v[3]+v[4];auto prev=reinterpret_cast<const uint32_t*>(p[2]);auto out=reinterpret_cast<uint32_t*>(p[3]);
    uint32_t ch=0;for(unsigned l=0;l<layers;++l){int32_t x=int32_t(e[l*nr+i]);if(x>0)ch+=x;}
    uint64_t re=0;for(unsigned s=0;s<ns;++s)re+=e[nr*layers+i*ns+s];
    // average_u32 has 8 uint32 lane accumulators; preserve wrap semantics.
    uint32_t q[8]={0,0,0,0,0,0,0,0};unsigned k=0;for(;k+8<=v[5];k+=8)for(unsigned l=0;l<8;++l)q[l]+=n0[k+l];uint64_t noise=0;for(unsigned l=0;l<8;++l)noise+=q[l];for(;k<v[5];++k)noise+=n0[k];
    bool reset=v[8]==v[6];out[i]=ch;out[nr+i]=avg64(re,ns)+(reset?0:prev[i]);out[2*nr+i]=avg64(noise,v[5])+(reset?0:prev[nr+i]);
#elif STAGE==3
    if(i)return;auto lut=reinterpret_cast<const uint32_t*>(p[0]);auto x=reinterpret_cast<const uint32_t*>(p[1]);auto out=reinterpret_cast<int32_t*>(p[2]);uint32_t sum=0;for(unsigned r=0;r<v[0];++r)sum+=x[r];
    int db=db_fixed(sum,lut);out[0]=int32_t(sum);out[1]=db;out[2]=int(float(db+30-db_fixed(v[2],lut))-90.3089986992f-a->f[0]);out[3]=db_ratio(sum,v[10],lut);
#elif STAGE==4
    MetricGeometry g{v[0],v[1],v[2],v[3],v[4],14,v[5],v[6],v[7],v[8]};metric_reduce(g,reinterpret_cast<const uint32_t*>(p[0]),reinterpret_cast<const float*>(p[1]),reinterpret_cast<const float*>(p[2]),reinterpret_cast<float*>(p[3]),false);
#elif STAGE==5
    MetricGeometry g{v[0],v[1],v[2],v[3],v[4],14,v[5],v[6],v[7],v[8]};metric_finish(g,reinterpret_cast<const float*>(p[0]),reinterpret_cast<float*>(p[1]),a->f[0],a->f[1]);
#else
#error STAGE
#endif
}
