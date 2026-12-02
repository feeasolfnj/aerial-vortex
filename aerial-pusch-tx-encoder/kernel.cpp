/* SPDX-License-Identifier: Apache-2.0
 * Matched MCS14/BG1/Z352 native Vortex TX encoder. Adapts the existing
 * Aerial Z224 packed rotations, Htype=3 parity solution and parallel CRC.
 */
#include <vx_spawn2.h>
#include "args.h"
constexpr unsigned A=14856,TB=1860,CB_DATA=930,CB=968,Z=352,W=11,K=22,N=68,M=46,NNZ=316,TILE=16,E=13800,KP=7464,FILL=280;
static inline uint8_t reverse8(uint8_t x){x=((x&0x55u)<<1)|((x>>1)&0x55u);x=((x&0x33u)<<2)|((x>>2)&0x33u);return uint8_t((x<<4)|(x>>4));}
static inline uint32_t gf_mul(uint32_t x,uint32_t y,uint32_t poly){uint32_t p=0;for(unsigned i=0;i<24;++i){if(y&1)p^=x;y>>=1;x=((x<<1)&0xffffffu)^((x>>23)?poly:0u);}return p;}
template<unsigned Len,uint32_t Poly,bool Reversed>static inline uint32_t crc(const uint8_t* in,const uint32_t* table,const uint32_t* factors){
    unsigned tid=threadIdx.x,nt=blockDim.x,lo=Len*tid/nt,hi=Len*(tid+1)/nt;
    uint32_t x=0;for(unsigned i=lo;i<hi;++i){unsigned b=Reversed?reverse8(in[i]):in[i];x=((x<<8)&0xffffffu)^table[(x>>16)^b];}
    auto p=reinterpret_cast<uint32_t*>(__local_mem());p[tid]=gf_mul(x,factors[tid],Poly);__syncthreads();
    for(unsigned d=nt/2;d;d>>=1){if(tid<d)p[tid]^=p[tid+d];__syncthreads();}return p[0];
}
static inline uint8_t crc_byte(uint32_t x,unsigned j){return reverse8(uint8_t(x>>(16-8*j)));}
static inline uint32_t rotate_word(const uint32_t* in,unsigned s,unsigned w){unsigned l=(w+s/32)%W,h=(l+1)%W,r=s%32;return r?(in[l]>>r)|(in[h]<<(32-r)):in[l];}
template<unsigned Base,bool Acc>static inline void rowmult(unsigned first,unsigned last,const uint32_t* in,uint32_t* out,const uint32_t* table){
    unsigned lane=threadIdx.x%TILE,tile=threadIdx.x/TILE,tiles=blockDim.x/TILE;auto rows=table;auto cols=rows+M+1;auto shifts=cols+NNZ;
    for(unsigned r=Base+tile;r<M;r+=tiles)for(unsigned w=lane;w<W;w+=TILE){uint32_t first_acc=0,second_acc=0;unsigned e=rows[r],end=rows[r+1];
        for(;e+1<end;e+=2){unsigned c0=cols[e],c1=cols[e+1];if(c0>=first&&c0<last)first_acc^=rotate_word(in+(c0-first)*W,shifts[e],w);if(c1>=first&&c1<last)second_acc^=rotate_word(in+(c1-first)*W,shifts[e+1],w);}
        first_acc^=second_acc;if(e<end&&cols[e]>=first&&cols[e]<last)first_acc^=rotate_word(in+(cols[e]-first)*W,shifts[e],w);unsigned i=r*W+w;out[i]=Acc?out[i]^first_acc:first_acc;}
    __syncthreads();
}
static inline unsigned physical(unsigned p){unsigned v=2*Z+p;return v>=KP?v+FILL:v;}
static inline uint32_t extract8(const uint32_t* a,unsigned p){unsigned d=p%32,w=p/32;uint32_t x=a[w]>>d;if(d>24)x|=a[w+1]<<(32-d);return x&255;}
static inline uint32_t select8(const uint32_t* a,unsigned p){unsigned v=2*Z+p;if(v>=KP||v+8<=KP)return extract8(a,physical(p));unsigned n=KP-v;return (extract8(a,v)&((1u<<n)-1))|((extract8(a,KP+FILL)&((1u<<(8-n))-1))<<n);}
static inline uint32_t spread8(uint32_t x){x=(x|(x<<12))&0x000f000fu;x=(x|(x<<6))&0x03030303u;return (x|(x<<3))&0x11111111u;}

__kernel void kernel_main(txenc_args_t* __UNIFORM__ a){
    unsigned tid=threadIdx.x,b=blockIdx.x,nt=blockDim.x;auto in=reinterpret_cast<const uint8_t*>(a->p0);auto out=reinterpret_cast<uint32_t*>(a->p1);auto tbl=reinterpret_cast<const uint32_t*>(a->p2);
#if TXENC_STAGE==0
    uint32_t r=crc<A/8,0x864cfbu,false>(in,tbl,reinterpret_cast<const uint32_t*>(a->p3));
    for(unsigned w=tid;w<TB/4;w+=nt){uint32_t v=0;for(unsigned j=0;j<4;++j){unsigned i=4*w+j;uint8_t x=i<A/8?reverse8(in[i]):crc_byte(r,i-A/8);v|=uint32_t(x)<<(8*j);}out[w]=v;}
#elif TXENC_STAGE==1
    in+=b*CB_DATA;out+=b*(CB/4);uint32_t r=crc<CB_DATA,0x800063u,true>(in,tbl,reinterpret_cast<const uint32_t*>(a->p3));
    for(unsigned w=tid;w<CB/4;w+=nt){uint32_t v=0;for(unsigned j=0;j<4;++j){unsigned i=4*w+j;uint8_t x=0;if(i<CB_DATA)x=in[i];else if(i<CB_DATA+3)x=crc_byte(r,i-CB_DATA);v|=uint32_t(x)<<(8*j);}out[w]=v;}
#elif TXENC_STAGE==2
    auto buf=reinterpret_cast<uint32_t*>(__local_mem());auto p=buf+K*W;auto ci=reinterpret_cast<const uint32_t*>(in)+b*K*W;
    for(unsigned i=tid;i<K*W;i+=nt)buf[i]=ci[i];__syncthreads();rowmult<0,false>(0,K,buf,p,tbl);
    uint32_t d0=0,d1=0,d2=0;if(tid<W){d0=p[tid];d1=p[tid+W];d2=p[tid+2*W];p[tid]=d0^d1^d2^p[tid+3*W];}__syncthreads();
    if(tid<W){uint32_t m0=p[tid],m1=d0^rotate_word(p,1,tid),m2=d1^m0^m1,m3=d2^m2;p[tid+W]=m1;p[tid+2*W]=m2;p[tid+3*W]=m3;}__syncthreads();
    rowmult<4,true>(K,K+4,p,p,tbl);out+=b*N*W;for(unsigned i=tid;i<N*W;i+=nt)out[i]=buf[i];
#elif TXENC_STAGE==3
    unsigned i=b*nt+tid;if(i>=(2*E+31)/32)return;auto code=reinterpret_cast<const uint32_t*>(in);unsigned g=i*32,cb=g/E,local=g%E;uint32_t v=0;
    if(local+32<=E){auto c=code+cb*N*W;unsigned p=local/4;for(unsigned s=0;s<4;++s)v|=spread8(select8(c,p+s*(E/4)))<<s;}
    else for(unsigned j=0;j<32&&g+j<2*E;++j){unsigned cb0=(g+j)/E,loc=(g+j)%E,pos=(loc%4)*(E/4)+loc/4,idx=physical(pos);auto c=code+cb0*N*W;v|=((c[idx/32]>>(idx%32))&1u)<<j;}
    out[i]=v;
#else
#error TXENC_STAGE must be 0..3
#endif
}
