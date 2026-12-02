/* SPDX-License-Identifier: Apache-2.0
 * Fixed-profile Vortex adaptation of the Aerial DLSCH data path.
 * CRC: same polynomial, bit ordering, positional contribution + XOR reduction
 * as cuPHY's crcDownlinkPdsch* kernels, implemented using contiguous lane
 * chunks instead of CUDA CLMUL/warp intrinsics. Rate matching: Aerial's
 * RV=0 buffer case, skipping filler, Qm=2 interleave and packed output.
 * The independent, separately compiled Aerial LDPC port is the middle kernel.
 */
#include <vx_spawn2.h>
#include "full_args.h"

#ifndef FULL_BLOCK_THREADS
#define FULL_BLOCK_THREADS 16
#endif
static constexpr unsigned NT=FULL_BLOCK_THREADS;
static constexpr unsigned PAYLOAD_BYTES=1185, TB_BYTES=1188, CB_PAYLOAD_BYTES=594;
static constexpr unsigned CB_BYTES=616, LDPC_WORDS=462, E=7200, OUT_WORDS=E/32;
static constexpr unsigned KD=4328,FILLER=152;
static constexpr uint32_t CRC_MASK=0xFFFFFFu, POLY_A=0x864CFBu, POLY_B=0x800063u;

static inline uint8_t reverse8(uint8_t x) {
    x=((x&0x55u)<<1)|((x>>1)&0x55u);
    x=((x&0x33u)<<2)|((x>>2)&0x33u);
    return uint8_t((x<<4)|(x>>4));
}

static inline uint32_t gf_mul(uint32_t x,uint32_t y,uint32_t poly) {
    uint32_t product=0;
    for(unsigned b=0;b<24;++b) {
        if(y&1u) product^=x;
        y>>=1;
        bool carry=(x&(1u<<23))!=0;
        x=(x<<1)&CRC_MASK;
        if(carry) x^=poly;
    }
    return product;
}

// Each lane computes its chunk's CRC and advances it by the suffix length.
// Linearity of CRC over GF(2) makes XOR of these partial remainders equal
// to the CRC of the complete bit string. This avoids a serial TB bottleneck.
template<unsigned LEN,uint32_t POLY>
static inline uint32_t crc_parallel(const uint8_t* in,const uint32_t* lut,const uint32_t* factors) {
    unsigned tid=threadIdx.x;
    unsigned lo=LEN*tid/NT,hi=LEN*(tid+1)/NT;
    uint32_t c=0;
    for(unsigned i=lo;i<hi;++i) {
        unsigned b=reverse8(in[i]);
        c=((c<<8)&CRC_MASK)^lut[(c>>16)^b];
    }
    auto partial=reinterpret_cast<uint32_t*>(__local_mem());
    partial[tid]=gf_mul(c,factors[tid],POLY);
    __syncthreads();
    for(unsigned stride=NT/2;stride;stride>>=1) {
        if(tid<stride) partial[tid]^=partial[tid+stride];
        __syncthreads();
    }
    return partial[0];
}

static inline uint8_t crc_byte(uint32_t crc,unsigned i) {
    return reverse8(uint8_t(crc>>(16-8*i)));
}

// Extract a contiguous packed 16-bit window. In this profile all requested
// windows are within the 14,784-bit punctured code word.
static inline uint32_t extract16(const uint32_t* a,unsigned bit) {
    unsigned w=bit/32,s=bit%32;
    uint32_t x=a[w]>>s;
    if(s>16) x|=a[w+1]<<(32-s);
    return x&0xffffu;
}
static inline uint32_t selected16(const uint32_t* a,unsigned pos) {
    if(pos>=KD) return extract16(a,pos+FILLER);
    if(pos+16<=KD) return extract16(a,pos);
    // Only the window [4320,4336) straddles the filler for this profile.
    unsigned lower=KD-pos;
    return (extract16(a,pos)&((1u<<lower)-1u)) |
           ((extract16(a,KD+FILLER)&((1u<<(16-lower))-1u))<<lower);
}
static inline uint32_t spread16(uint32_t x) {
    x=(x|(x<<8))&0x00ff00ffu;
    x=(x|(x<<4))&0x0f0f0f0fu;
    x=(x|(x<<2))&0x33333333u;
    return (x|(x<<1))&0x55555555u;
}

__kernel void kernel_main(full_args_t* __UNIFORM__ arg) {
    unsigned id=threadIdx.x,block=blockIdx.x;
    auto in=reinterpret_cast<const uint8_t*>(arg->input_addr);
    auto out=reinterpret_cast<uint32_t*>(arg->output_addr);
    auto aux=reinterpret_cast<const uint32_t*>(arg->aux_addr);

#if FULL_STAGE == 1
    // prepare_crc_buffers: reverse each byte's bit order and pad to words.
    in+=block*TB_BYTES;
    out+=block*(TB_BYTES/4);
    for(unsigned word=id;word<TB_BYTES/4;word+=NT) {
        uint32_t v=0;
        for(unsigned b=0;b<4;++b) {
            unsigned i=word*4+b;
            if(i<PAYLOAD_BYTES) v|=uint32_t(reverse8(in[i]))<<(8*b);
        }
        out[word]=v;
    }
#elif FULL_STAGE == 2
    // Transport-block CRC24A; append the three CRC bytes in LDPC bit order.
    in+=block*TB_BYTES;
    out+=block*(TB_BYTES/4);
    uint32_t crc=crc_parallel<PAYLOAD_BYTES,POLY_A>(in,aux,aux+512);
    for(unsigned word=id;word<TB_BYTES/4;word+=NT) {
        uint32_t v=0;
        for(unsigned b=0;b<4;++b) {
            unsigned i=word*4+b;
            uint8_t x=i<PAYLOAD_BYTES?in[i]:crc_byte(crc,i-PAYLOAD_BYTES);
            v|=uint32_t(x)<<(8*b);
        }
        out[word]=v;
    }
#elif FULL_STAGE == 3
    // Aerial CB segmentation: two 594-byte portions, append CRC24B to each,
    // then zero all 19 filler bytes so the LDPC input is 616 bytes (4928 bits).
    in+=block*CB_PAYLOAD_BYTES;
    out+=block*(CB_BYTES/4);
    uint32_t crc=crc_parallel<CB_PAYLOAD_BYTES,POLY_B>(in,aux+256,aux+512+NT);
    for(unsigned word=id;word<CB_BYTES/4;word+=NT) {
        uint32_t v=0;
        for(unsigned b=0;b<4;++b) {
            unsigned i=word*4+b;
            uint8_t x=0;
            if(i<CB_PAYLOAD_BYTES) x=in[i];
            else if(i<CB_PAYLOAD_BYTES+3) x=crc_byte(crc,i-CB_PAYLOAD_BYTES);
            v|=uint32_t(x)<<(8*b);
        }
        out[word]=v;
    }
#elif FULL_STAGE == 4
    // Aerial RV0 buffer case: Qm=2 bit selection + interleaving + CB merge
    // in one kernel. E=7200 < N-F, so no circular wrap in this profile.
    auto ldpc=reinterpret_cast<const uint32_t*>(in)+block*LDPC_WORDS;
    out+=block*OUT_WORDS;
    for(unsigned word=id;word<OUT_WORDS;word+=NT) {
        uint32_t v=0;
        for(unsigned b=0;b<32;++b) {
            unsigned pos=word*32+b;
            unsigned src=(pos%2)*(E/2)+pos/2;
            if(src>=KD) src+=FILLER;
            v|=((ldpc[src/32]>>(src%32))&1u)<<b;
        }
        out[word]=v;
    }
#elif FULL_STAGE == 5
    // Word-level variant of the same rate-matching mapping. Every output
    // word is 16 adjacent bits from each QPSK stream, interleaved via masks.
    auto ldpc=reinterpret_cast<const uint32_t*>(in)+block*LDPC_WORDS;
    out+=block*OUT_WORDS;
    for(unsigned word=id;word<OUT_WORDS;word+=NT) {
        unsigned p=word*16;
        uint32_t a=selected16(ldpc,p),b=selected16(ldpc,p+E/2);
        out[word]=spread16(a)|(spread16(b)<<1);
    }
#else
#error FULL_STAGE must be 1..5
#endif
}
