#pragma once
#include <stdint.h>
#include <math.h>

// Native measurement math adapted from Aerial cuPHY pusch_rssi.cu
// (NVIDIA, Apache-2.0). H layout [time, layer, rx, allocated subcarrier];
// IQ layout [rx, symbol, carrier subcarrier], packed little-endian FP16 pairs.
struct MetricGeometry { unsigned nr, layers, carrier, first_sc, f, ns, nd, nh, early, dmrs_mask; };
static inline float metric_half(uint16_t h) {
    uint32_t s=uint32_t(h&0x8000u)<<16,e=(h>>10)&31,m=h&1023;
    if(e==31)return __builtin_bit_cast(float,s|0x7f800000u|(m<<13));
    if(e)return __builtin_bit_cast(float,s|((e+112)<<23)|(m<<13));
    if(!m)return __builtin_bit_cast(float,s);
    int p=-14;while(!(m&1024)){m<<=1;--p;}
    return __builtin_bit_cast(float,s|(uint32_t(p+127)<<23)|((m&1023)<<13));
}
static inline unsigned metric_sym(uint32_t mask,unsigned n){for(unsigned s=0;s<14;++s)if(mask&(1u<<s)){if(!n)return s;--n;}return 0;}
static inline float metric_power(const float* x){return x[0]*x[0]+x[1]*x[1];}
static inline float metric_db(float x){return 10.f*log10f(x);}
static inline float metric_ree(float gain){
    // Aerial's bias-corrected 1-layer MMSE ReeInv, with same caps.
    float ree=1.f/(1.f+gain),lambda=ree<1.f?1.f/(1.f-ree):10.f;
    if(lambda>10.f)lambda=10.f;float v=1.f/(lambda*ree);return v>10000.f?10000.f:v;
}
static inline void metric_reduce(const MetricGeometry& g,const uint32_t* iq,const float* h,
                                 const float* ree_or_noise,float* partial,bool resident){
    unsigned job=blockIdx.x,tid=threadIdx.x,nt=blockDim.x;
    unsigned ny=g.nr*g.nd,nh=g.nh*g.layers*g.nr;float sum=0.f;
    if(job<ny){unsigned d=job/g.nr,r=job%g.nr,s=metric_sym(g.dmrs_mask,d);auto in=iq+(r*g.ns+s)*g.carrier+g.first_sc;
        for(unsigned f=tid;f<g.f;f+=nt){uint32_t x=in[f];float y=metric_half(x&65535u),z=metric_half(x>>16);sum+=y*y+z*z;}}
    else if(job<ny+nh){unsigned j=job-ny;auto in=h+2*j*g.f;for(unsigned f=tid;f<g.f;f+=nt)sum+=metric_power(in+2*f);}
    else {unsigned l=job-ny-nh;
        if(resident){ // single-layer, last estimate: construct precisions from resident H and noise weights
            for(unsigned f=tid;f<g.f;f+=nt){float gain=0;for(unsigned r=0;r<g.nr;++r)gain+=metric_power(h+2*((((g.nh-1)*g.layers+l)*g.nr+r)*g.f+f))*ree_or_noise[g.nr+r];sum+=metric_ree(gain);}}
        else {auto in=ree_or_noise+l*g.f;for(unsigned f=tid;f<g.f;f+=nt)sum+=in[f];}}
    auto tmp=reinterpret_cast<float*>(__local_mem());tmp[tid]=sum;__syncthreads();
    for(unsigned d=nt/2;d;d>>=1){if(tid<d)tmp[tid]+=tmp[tid+d];__syncthreads();}
    if(!tid)partial[job]=tmp[0];
}
// Output [nd*nr per DMRS/antenna RSSI in dB] + 10 summary fields:
// RSSI, early RSSI, RSRP, early RSRP, noise pre/post, SINR pre/post,
// early noise, early SINR. All in dB, not dBm (no RF gain calibration).
static inline void metric_finish(const MetricGeometry& g,const float* partial, float* out,
                                 float noise_db,float early_noise_db){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x,ny=g.nr*g.nd,nh=g.nh*g.layers*g.nr;
    if(i<ny)out[i]=metric_db(partial[i]);
    else if(i==ny){float total=0,early=0,hs=0,hs0=0,rs=0;
        for(unsigned j=0;j<ny;++j){float x=partial[j];total+=x;if(j<g.early*g.nr)early+=x;}
        for(unsigned j=0;j<nh;++j){float x=partial[ny+j];hs+=x;if(j<g.layers*g.nr)hs0+=x;}
        for(unsigned l=0;l<g.layers;++l)rs+=partial[ny+nh+l];
        float rp=metric_db(hs/(g.f*g.nr*g.nh)),rp0=metric_db(hs0/(g.f*g.nr));
        float post=metric_db(float(g.f*g.layers)/rs);auto p=out+ny;
        p[0]=metric_db(total/g.nd);p[1]=metric_db(early/g.early);p[2]=rp;p[3]=rp0;
        p[4]=noise_db;p[5]=post;p[6]=rp-noise_db;p[7]=-post;p[8]=early_noise_db;p[9]=rp0-early_noise_db;
    }
}
