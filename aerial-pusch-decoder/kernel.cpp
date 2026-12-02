/* SPDX-License-Identifier: Apache-2.0
 * Native Vortex baseline: Aerial BG1 sparse graph and layered min-sum
 * processing, FP32 messages (not a bit-identical NVIDIA half2 implementation).
 * RV0 rate recovery, two CBs, byte-aligned TB/CB CRC24 and payload assembly.
 */
#include <vx_spawn2.h>
#include "args.h"

constexpr unsigned M=46,NNZ=316,KB=22,NC=68;
constexpr float FILL=64.0f,ALPHA=.75f;
static inline float ab(float x){return x<0?-x:x;}
static inline float clip(float x,float cap){return x>cap?cap:(x< -cap?-cap:x);}
static inline unsigned vid(unsigned t,unsigned s,unsigned c,unsigned z){
    unsigned p=t+s;return c*z+(p>=z?p-z:p);
}
static inline uint32_t crc_update(uint32_t r,unsigned b,uint32_t poly){
    unsigned fb=((r>>23)^b)&1u;
    return ((r<<1)&0xffffffu)^(fb?poly:0u);
}
static inline uint32_t gf_mul(uint32_t x,uint32_t y,uint32_t poly){
    uint32_t r=0;for(unsigned b=0;b<24;++b){if(y&1u)r^=x;y>>=1;x=crc_update(x,0,poly);}return r;
}
// The direct CRC recurrence is linear: each contiguous chunk remainder is
// multiplied by x^(remaining bits), then XOR-reduced inside the block.
static inline uint32_t parallel_crc(const uint8_t* bits,unsigned len,
        const uint32_t* factors,uint32_t poly){
    unsigned tid=threadIdx.x,nt=blockDim.x;
    unsigned lo=len*tid/nt,hi=len*(tid+1)/nt;
    uint32_t r=0;for(unsigned p=lo;p<hi;++p)r=crc_update(r,bits[p],poly);
    auto partial=reinterpret_cast<uint32_t*>(__local_mem());
    partial[tid]=gf_mul(r,factors[tid],poly);__syncthreads();
    for(unsigned d=nt/2;d;d>>=1){if(tid<d)partial[tid]^=partial[tid+d];__syncthreads();}
    return partial[0];
}

__kernel void kernel_main(decode_args_t* __UNIFORM__ a) {
    unsigned tid=threadIdx.x,block=blockIdx.x,z=a->z,k=KB*z,nb=NC*z;
#if DEC_STAGE==0
    // Deinterleave, undo RV0 rate matching, insert punctures/known fillers.
    unsigned i=block*blockDim.x+tid;if(i>=2*nb)return;
    unsigned cb=i/nb,v=i%nb;
    auto in=reinterpret_cast<const float*>(a->p0)+cb*a->e;
    auto app=reinterpret_cast<float*>(a->p1);
    float x=0;
    if(v>=a->kprime&&v<k)x=FILL;
    else if(v>=2*z){
        unsigned p=v-2*z-(v>=k?k-a->kprime:0);
        unsigned usable=(NC-2)*z-(k-a->kprime);
        unsigned columns=a->e/a->qm;
        // RV0 repeat accumulation; missing positions remain neutral.
        for(unsigned j=p;j<a->e;j+=usable){
            unsigned src=(j%columns)*a->qm+j/columns;
            x+=in[src]*a->llr_scale;
        }
        x=clip(x,32.0f);
    }
    app[i]=x;
#elif DEC_STAGE==1
    // One independent thread block per code block; a lane owns lifting
    // positions of one check row. Columns are unique within a base row.
    auto app=reinterpret_cast<float*>(a->p0)+block*nb;
    auto msg=reinterpret_cast<float*>(a->p1)+block*NNZ*z;
    auto table=reinterpret_cast<const uint32_t*>(a->p2);
    auto rows=table;auto cols=rows+M+1;auto shifts=cols+NNZ;
    auto hard=reinterpret_cast<uint8_t*>(a->p3)+block*nb;
    auto stats=reinterpret_cast<uint32_t*>(a->p4)+block*2;
    auto scratch=reinterpret_cast<uint32_t*>(__local_mem());
    for(unsigned i=tid;i<NNZ*z;i+=blockDim.x)msg[i]=0;
    __syncthreads();
    unsigned it=0,syndrome=0;
    for(;it<a->max_iter;++it){
        for(unsigned row=0;row<M;++row){
            unsigned begin=rows[row],end=rows[row+1];
            for(unsigned t=tid;t<z;t+=blockDim.x){
                float min0=1.0e9f,min1=1.0e9f;
                unsigned idx=begin;bool parity=false;
                for(unsigned e=begin;e<end;++e){
                    unsigned v=vid(t,shifts[e],cols[e],z);
                    float q=(v>=a->kprime&&v<k)?FILL:app[v]-msg[e*z+t];
                    float m=ab(q);parity^=(q<0);
                    if(m<min0){min1=min0;min0=m;idx=e;}
                    else if(m<min1)min1=m;
                }
                for(unsigned e=begin;e<end;++e){
                    unsigned v=vid(t,shifts[e],cols[e],z);
                    bool filler=v>=a->kprime&&v<k;
                    float q=filler?FILL:app[v]-msg[e*z+t];
                    float m=ALPHA*(e==idx?min1:min0);
                    float r=(parity^(q<0))?-m:m;
                    msg[e*z+t]=r;
                    app[v]=filler?FILL:clip(q+r,64.0f);
                }
            }
            __syncthreads();
        }
        // Check parity after a complete sweep for early termination.
        unsigned bad=0;
        for(unsigned t=tid;t<z;t+=blockDim.x){
            for(unsigned row=0;row<M;++row){
                bool p=false;
                for(unsigned e=rows[row];e<rows[row+1];++e)
                    p^=app[vid(t,shifts[e],cols[e],z)]<0;
                bad+=p;
            }
        }
        scratch[tid]=bad;__syncthreads();
        for(unsigned d=blockDim.x/2;d;d>>=1){
            if(tid<d)scratch[tid]+=scratch[tid+d];
            __syncthreads();
        }
        syndrome=scratch[0];
        __syncthreads();
        if(!syndrome){++it;break;}
    }
    for(unsigned p=tid;p<nb;p+=blockDim.x)hard[p]=app[p]<0;
    if(!tid){stats[0]=it;stats[1]=syndrome;}
#elif DEC_STAGE==2
    // CB CRC24B and removal of per-block CRC. The output is TB bit order.
    auto hard=reinterpret_cast<const uint8_t*>(a->p0)+block*nb;
    auto tb=reinterpret_cast<uint8_t*>(a->p1)+block*(a->kprime-24);
    auto cbr=reinterpret_cast<uint32_t*>(a->p2);
    for(unsigned p=tid;p<a->kprime-24;p+=blockDim.x)tb[p]=hard[p];
#if DEC_PARALLEL_CRC
    uint32_t r=parallel_crc(hard,a->kprime,reinterpret_cast<const uint32_t*>(a->p3),0x800063u);
    if(!tid)cbr[block]=r;
#else
    if(!tid){uint32_t r=0;for(unsigned p=0;p<a->kprime;++p)r=crc_update(r,hard[p],0x800063u);cbr[block]=r;}
#endif
#elif DEC_STAGE==3
    // TB CRC24A, bit packing to original byte stream (MSB first).
    auto tb=reinterpret_cast<const uint8_t*>(a->p0);
    auto out=reinterpret_cast<uint8_t*>(a->p1);
    auto tbr=reinterpret_cast<uint32_t*>(a->p2);
    for(unsigned b=tid;b<a->a/8;b+=blockDim.x){
        unsigned x=0;for(unsigned j=0;j<8;++j)x=(x<<1)|tb[8*b+j];out[b]=x;
    }
#if DEC_PARALLEL_CRC
    uint32_t r=parallel_crc(tb,a->a+24,reinterpret_cast<const uint32_t*>(a->p3),0x864cfbu);
    if(!tid)tbr[0]=r;
#else
    if(!tid){uint32_t r=0;for(unsigned p=0;p<a->a+24;++p)r=crc_update(r,tb[p],0x864cfbu);tbr[0]=r;}
#endif
#else
#error DEC_STAGE must be 0..3
#endif
}
