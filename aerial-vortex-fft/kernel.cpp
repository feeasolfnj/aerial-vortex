/* Q15 compatibility path derived from XSAI/OAI oai_dfts_rvv.h, OAI Public
 * License 1.1; see README. Floating path independently implements radix-2
 * complex transforms (cuFFTDx-compatible sign and optional normalization).
 */
#include <vx_spawn2.h>
#include "args.h"
struct QPair{uint32_t a,b;};
struct IQ{float r,i;};
static inline int real(uint32_t x){return int16_t(x&65535);}
static inline int imag(uint32_t x){return int16_t(x>>16);}
static inline uint32_t pack(int r,int i){return (uint32_t(r)&65535)|(uint32_t(i)<<16);}
static inline int qclip(uint32_t x,unsigned s){int y=int32_t(x+(1u<<(s-1)))>>s;return y>32767?32767:y< -32768?-32768:y;}
static inline QPair qbf(uint32_t a,uint32_t b,uint32_t tw,bool inv,unsigned shift){
    int ar=real(a),ai=imag(a),br=real(b),bi=imag(b),wr=real(tw),wi=imag(tw);if(inv)wi=-wi;
    uint32_t tr=uint32_t(br*wr)-uint32_t(bi*wi),ti=uint32_t(br*wi)+uint32_t(bi*wr),xr=uint32_t(ar*32767),xi=uint32_t(ai*32767);
    return {pack(qclip(xr+tr,shift),qclip(xi+ti,shift)),pack(qclip(xr-tr,shift),qclip(xi-ti,shift))};}
static inline uint32_t qscale(uint32_t x,bool s){return s?pack(qclip(uint32_t(real(x)*23170),15),qclip(uint32_t(imag(x)*23170),15)):x;}

template<unsigned WIDTH>static inline void qlocal(uint32_t* x,const uint32_t* tw,bool inv){
    constexpr unsigned half=WIDTH/2,shift=WIDTH<=32?16:15;
    for(unsigned k=threadIdx.x;k<128;k+=blockDim.x){unsigned j=k%half,a=(k/half)*WIDTH+j;auto p=qbf(x[a],x[a+half],tw[j*(2048/WIDTH)],inv,shift);x[a]=p.a;x[a+half]=p.b;}
    __syncthreads();
}
static inline IQ add(IQ a,IQ b){return{a.r+b.r,a.i+b.i};}
static inline IQ sub(IQ a,IQ b){return{a.r-b.r,a.i-b.i};}
static inline IQ mul(IQ a,IQ w,bool inv){if(inv)w.i=-w.i;return{a.r*w.r-a.i*w.i,a.r*w.i+a.i*w.r};}
static inline IQ times(IQ a,float x){return{a.r*x,a.i*x};}
template<unsigned WIDTH>static inline void flocal(IQ* x,const IQ* tw,unsigned n,unsigned len,bool inv){
    constexpr unsigned half=WIDTH/2;
    for(unsigned k=threadIdx.x;k<len/2;k+=blockDim.x){unsigned j=k%half,a=(k/half)*WIDTH+j;IQ u=x[a],b=mul(x[a+half],tw[j*(n/WIDTH)],inv);x[a]=add(u,b);x[a+half]=sub(u,b);}
    __syncthreads();
}

__kernel void kernel_main(FftArg* __UNIFORM__ a){auto p=a->p;auto v=a->v;unsigned tid=threadIdx.x,nt=blockDim.x,i=blockIdx.x*nt+tid;
#if STAGE==0
    // Eight independent 256-point tiles per transform; bit reversal on load.
    auto in=reinterpret_cast<const uint32_t*>(p[0]);auto tw=reinterpret_cast<const uint32_t*>(p[1]);auto rev=reinterpret_cast<const uint32_t*>(p[2]);auto out=reinterpret_cast<uint32_t*>(p[3]);auto x=reinterpret_cast<uint32_t*>(__local_mem());
    unsigned b=blockIdx.x/8,seg=blockIdx.x%8,base=seg*256;for(unsigned j=tid;j<256;j+=nt)x[j]=in[b*2048+rev[base+j]];__syncthreads();
    bool inv=v[0];qlocal<2>(x,tw,inv);qlocal<4>(x,tw,inv);qlocal<8>(x,tw,inv);qlocal<16>(x,tw,inv);qlocal<32>(x,tw,inv);qlocal<64>(x,tw,inv);qlocal<128>(x,tw,inv);qlocal<256>(x,tw,inv);
    for(unsigned j=tid;j<256;j+=nt)out[b*2048+base+j]=x[j];
#elif STAGE==1
    // Fuse the 512 and 1024 widths. One lane owns four independent words.
    if(i>=v[1]*512)return;auto data=reinterpret_cast<uint32_t*>(p[0])+(i/512)*2048;auto tw=reinterpret_cast<const uint32_t*>(p[1]);unsigned j=i%256,base=(i%512)/256*1024;auto x=data+base+j;bool inv=v[0];
    auto u=qbf(x[0],x[256],tw[4*j],inv,15),w=qbf(x[512],x[768],tw[4*j],inv,15);
    auto l=qbf(u.a,w.a,tw[2*j],inv,15),h=qbf(u.b,w.b,tw[2*(j+256)],inv,15);x[0]=l.a;x[256]=h.a;x[512]=l.b;x[768]=h.b;
#elif STAGE==2
    if(i>=v[1]*1024)return;auto x=reinterpret_cast<const uint32_t*>(p[0])+(i/1024)*2048;auto tw=reinterpret_cast<const uint32_t*>(p[1]);auto out=reinterpret_cast<uint32_t*>(p[2])+(i/1024)*2048;unsigned j=i%1024;auto z=qbf(x[j],x[j+1024],tw[j],v[0],15);out[j]=qscale(z.a,v[2]);out[j+1024]=qscale(z.b,v[2]);
#elif STAGE==3
    // Floating complex FFT: tile-local work, then one kernel per global pass.
    unsigned n=v[0],len=n<256?n:256,tiles=n/len,b=blockIdx.x/tiles,base=(blockIdx.x%tiles)*len;bool inv=v[2];auto in=reinterpret_cast<const IQ*>(p[0]);auto tw=reinterpret_cast<const IQ*>(p[1]);auto rev=reinterpret_cast<const uint32_t*>(p[2]);auto out=reinterpret_cast<IQ*>(p[3]);auto x=reinterpret_cast<IQ*>(__local_mem());
    for(unsigned j=tid;j<len;j+=nt)x[j]=in[b*n+rev[base+j]];__syncthreads();
    flocal<2>(x,tw,n,len,inv);flocal<4>(x,tw,n,len,inv);flocal<8>(x,tw,n,len,inv);flocal<16>(x,tw,n,len,inv);flocal<32>(x,tw,n,len,inv);flocal<64>(x,tw,n,len,inv);flocal<128>(x,tw,n,len,inv);if(len>=256)flocal<256>(x,tw,n,len,inv);
    for(unsigned j=tid;j<len;j+=nt)out[b*n+base+j]=x[j];
#elif STAGE==4
    unsigned n=v[0],width=v[3],half=width/2;if(i>=v[1]*(n/2))return;unsigned j=(i%(n/2))%half,k=(i%(n/2))/half*width+j;auto x=reinterpret_cast<IQ*>(p[0])+(i/(n/2))*n;auto tw=reinterpret_cast<const IQ*>(p[1]);IQ u=x[k],b=mul(x[k+half],tw[j*(n/width)],v[2]);x[k]=add(u,b);x[k+half]=sub(u,b);
#elif STAGE==5
    if(i>=v[0]*v[1])return;auto x=reinterpret_cast<const IQ*>(p[0]);auto out=reinterpret_cast<IQ*>(p[1]);out[i]=times(x[i],a->f[0]);
#elif STAGE==6
    // Active centered frequency grid -> full FFT order with zero guard bands.
    unsigned n=v[0],f=v[2],lo=v[3];if(i>=v[1]*n)return;unsigned b=i/n,j=i%n,centered=(j+n/2)%n;auto in=reinterpret_cast<const IQ*>(p[0]);auto out=reinterpret_cast<IQ*>(p[1]);out[i]=(centered>=lo&&centered<lo+f)?in[b*f+centered-lo]:IQ{0,0};
#elif STAGE==7
    // Insert cyclic prefix using per-symbol CP length and offsets.
    unsigned n=v[0],b=blockIdx.x;auto in=reinterpret_cast<const IQ*>(p[0])+b*n;auto cp=reinterpret_cast<const uint32_t*>(p[1]);auto off=reinterpret_cast<const uint32_t*>(p[2]);auto out=reinterpret_cast<IQ*>(p[3])+off[b];unsigned c=cp[b];
    for(unsigned j=tid;j<n+c;j+=nt)out[j]=in[j<c?n-c+j:j-c];
#elif STAGE==8
    unsigned n=v[0],b=blockIdx.x;auto cp=reinterpret_cast<const uint32_t*>(p[1]);auto off=reinterpret_cast<const uint32_t*>(p[2]);auto in=reinterpret_cast<const IQ*>(p[0])+off[b]+cp[b];auto out=reinterpret_cast<IQ*>(p[3])+b*n;
    for(unsigned j=tid;j<n;j+=nt)out[j]=in[j];
#elif STAGE==9
    unsigned n=v[0],f=v[2],lo=v[3];if(i>=v[1]*f)return;unsigned b=i/f,j=i%f;auto in=reinterpret_cast<const IQ*>(p[0]);auto out=reinterpret_cast<IQ*>(p[1]);out[i]=in[b*n+(lo+j+n/2)%n];
#elif STAGE==10
    // Bluestein: multiply by chirp and zero-pad the batched input.
    unsigned m=v[0],n=v[1];if(i>=m*v[2])return;unsigned j=i%m,b=i/m;auto in=reinterpret_cast<const IQ*>(p[0]);auto chirp=reinterpret_cast<const IQ*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);out[i]=j<n?mul(in[b*n+j],chirp[j],false):IQ{0,0};
#elif STAGE==11
    // Pointwise product of the two spectra; one kernel spectrum is shared.
    unsigned m=v[0];if(i>=m*v[1])return;auto x=reinterpret_cast<IQ*>(p[0]);auto b=reinterpret_cast<const IQ*>(p[1]);x[i]=mul(x[i],b[i%m],false);
#elif STAGE==12
    unsigned m=v[0],n=v[1];if(i>=n*v[2])return;unsigned j=i%n,b=i/n;auto in=reinterpret_cast<const IQ*>(p[0]);auto chirp=reinterpret_cast<const IQ*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);out[i]=times(mul(in[b*m+j],chirp[j],false),a->f[0]);
#else
#error STAGE
#endif
}
