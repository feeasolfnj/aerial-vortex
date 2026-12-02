/* SPDX-License-Identifier: Apache-2.0
 * PUSCH UCI multiplexing, global Gold scrambling with x/y placeholders,
 * demultiplexing with ACK-punctured LLR erasures and CSI2 table control.
 * Resource descriptors follow Aerial 5GModel/pxsch reference mappings.
 */
#include <vx_spawn2.h>
#include "args.h"
static inline unsigned gb(const uint32_t* g,unsigned i){return (g[i/32]>>(i%32))&1;}
static inline int token(uint32_t m,const uint32_t* sch,const int8_t* a,const int8_t* c1,const int8_t* c2){
    unsigned kind=m>>28,j=m&0x0fffffffu;if(kind==0)return gb(sch,j);if(kind==1)return a[j];if(kind==2)return c1[j];if(kind==3)return c2[j];return 0;
}
__kernel void kernel_main(UciArg* __UNIFORM__ a){unsigned i=blockIdx.x*blockDim.x+threadIdx.x;auto p=a->p;auto v=a->v;
#if STAGE==0
    // Small-block transmit rate matching. x=-1, y=-2 must survive until
    // the shared PUSCH scrambling step, not be replaced before mapping.
    unsigned E=v[0],K=v[1],Q=v[2];if(i>=E)return;auto in=reinterpret_cast<const uint8_t*>(p[0]);auto book=reinterpret_cast<const uint32_t*>(p[1]);auto out=reinterpret_cast<int8_t*>(p[2]);
    if(K==1){unsigned j=i%Q;out[i]=j==0?in[0]:j==1?-2:-1;}
    else if(K==2){unsigned j=i%Q,g=(i/Q)%3;unsigned x=in[0],y=in[1],z=x^y;out[i]=j>1?-1:g==0?(j?y:x):g==1?(j?x:z):(j?z:y);}
    else{unsigned k=0;for(unsigned j=0;j<K;++j)k|=unsigned(in[j])<<j;out[i]=(book[k]>>(31-i%32))&1;}
#elif STAGE==1
    // One thread per 32-bit output word. Channel interleaving / allocation
    // is already represented by the checked host descriptor, as in cuPHY.
    unsigned E=v[0],words=(E+31)/32;if(i>=words)return;auto map=reinterpret_cast<const uint32_t*>(p[0]);auto sch=reinterpret_cast<const uint32_t*>(p[1]);auto ack=reinterpret_cast<const int8_t*>(p[2]);auto c1=reinterpret_cast<const int8_t*>(p[3]);auto c2=reinterpret_cast<const int8_t*>(p[4]);auto g=reinterpret_cast<const uint32_t*>(p[5]);auto out=reinterpret_cast<uint32_t*>(p[6]);auto t=reinterpret_cast<int8_t*>(p[7]);uint32_t z=0;
    for(unsigned j=0;j<32;++j){unsigned k=32*i+j,j0=k<E?k:E-1;int x=token(map[j0],sch,ack,c1,c2);unsigned bit;if(x==-1)bit=1;else if(x==-2){unsigned prev=j0?j0-1:0;bit=unsigned(token(map[prev],sch,ack,c1,c2))^gb(g,prev);}else bit=unsigned(x)^gb(g,j0);if(k<E){z|=(bit&1)<<j;t[k]=x;}}
    out[i]=z;
#elif STAGE==2
    // Read global bit position for each output rate-match LLR. Punctured data
    // or CSI2 entries have sentinel positions and get a neutral LLR=0.
    unsigned E=v[0],K=v[1],Q=v[2];if(i>=E)return;auto in=reinterpret_cast<const float*>(p[0]);auto map=reinterpret_cast<const uint32_t*>(p[1]);auto g=reinterpret_cast<const uint32_t*>(p[2]);auto out=reinterpret_cast<float*>(p[3]);unsigned j=map[i];if(j==0xffffffffu){out[i]=0;return;}unsigned q=i%Q;
    if(K&&K<=2&&q>=2){out[i]=0;return;}unsigned descr=(K==1&&q==1)?j-1:j;out[i]=gb(g,descr)?-in[j]:in[j];
#elif STAGE==3
    // FAPIv3-style CSI2 length selection from several decoded CSI1 fields.
    if(i)return;auto c1=reinterpret_cast<const uint8_t*>(p[0]);auto off=reinterpret_cast<const uint32_t*>(p[1]);auto sz=reinterpret_cast<const uint32_t*>(p[2]);auto table=reinterpret_cast<const uint32_t*>(p[3]);auto out=reinterpret_cast<uint32_t*>(p[4]);unsigned index=0;for(unsigned j=0;j<v[0];++j)for(unsigned k=0;k<sz[j];++k)index=(index<<1)|(c1[off[j]+k]&1);unsigned A=index<v[1]?table[index]:0xffffffffu;out[0]=A;out[1]=index;
    // Same CSI2 Q' and G allocation as Aerial csi2Ctrl, with exact
    // fixed-point beta (8ths) to avoid floating ceil boundary differences.
    unsigned M=v[2],Ksum=v[3],unit=v[4],qa=v[5],q1=v[6],cap=v[7],beta8=v[8],has_data=v[9];if(A==0xffffffffu||(has_data&&cap<qa+q1)||M<qa+q1){out[2]=out[3]=0xffffffffu;return;}
    unsigned q2=0;if(A){if(has_data){unsigned crc=A<=11?0:A<=19?6:11;uint64_t den=uint64_t(Ksum)*8u,num=uint64_t(A+crc)*beta8*M;unsigned req=(num+den-1)/den;q2=req<cap-qa-q1?req:cap-qa-q1;}else q2=M-qa-q1;}
    out[2]=q2*unit;out[3]=has_data?(M-qa-q1-q2)*unit:0;
#elif STAGE==4
    // Byte-per-bit interface for a short decoded candidate or two polar CBs.
    unsigned A=v[0];if(i>=A)return;auto out=reinterpret_cast<uint8_t*>(p[1]);if(!v[1]){unsigned idx=*reinterpret_cast<const uint32_t*>(p[0]);out[i]=(idx>>i)&1;}
    else{auto in=reinterpret_cast<const uint8_t*>(p[0]);unsigned n=v[2],j=i<A/2?i+(A&1):n+i-A/2;out[i]=in[j];}
#else
#error STAGE
#endif
}
