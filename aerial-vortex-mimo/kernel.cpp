/* SPDX-License-Identifier: Apache-2.0
 * Native Vortex implementation of NR type-1 DMRS FD-OCC layer separation,
 * complex receive covariance and the cuPHY MMSE equations G=I+H^H R^-1 H,
 * Ree=G^-1, C=Ree H^H R^-1. LDL^H factorization is used for HPD matrices.
 * Static slot channel, explicit noise-only observations, linear interpolation.
 */
#include <vx_spawn2.h>
#include "args.h"
struct IQ {float r,i;};
static inline IQ add(IQ a,IQ b){return {a.r+b.r,a.i+b.i};}
static inline IQ sub(IQ a,IQ b){return {a.r-b.r,a.i-b.i};}
static inline IQ conj(IQ a){return {a.r,-a.i};}
static inline IQ mul(IQ a,IQ b){return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};}
static inline IQ scale(IQ a,float s){return {a.r*s,a.i*s};}
static inline float norm(IQ a){return a.r*a.r+a.i*a.i;}
static inline float mx(float x,float y){return x>y?x:y;}
static inline float mn(float x,float y){return x<y?x:y;}
template<unsigned MAX> static inline void hinv(const IQ* in,IQ* out,unsigned n){
    // A=L D L^H, then solve A X=I. Input and output are row-major n*n.
    IQ lower[MAX*MAX],y[MAX],x[MAX];float diag[MAX];
    for(unsigned k=0;k<n;++k){
        float d=in[k*n+k].r;for(unsigned j=0;j<k;++j)d-=norm(lower[k*MAX+j])*diag[j];
        diag[k]=mx(d,1e-10f);lower[k*MAX+k]={1,0};
        for(unsigned i=k+1;i<n;++i){IQ v=in[i*n+k];for(unsigned j=0;j<k;++j)v=sub(v,scale(mul(lower[i*MAX+j],conj(lower[k*MAX+j])),diag[j]));lower[i*MAX+k]=scale(v,1.f/diag[k]);}
    }
    for(unsigned col=0;col<n;++col){
        for(unsigned i=0;i<n;++i){IQ v={i==col?1.f:0.f,0};for(unsigned j=0;j<i;++j)v=sub(v,mul(lower[i*MAX+j],y[j]));y[i]=v;}
        for(int i=int(n)-1;i>=0;--i){IQ v=scale(y[i],1.f/diag[i]);for(unsigned j=unsigned(i)+1;j<n;++j)v=sub(v,mul(conj(lower[j*MAX+i]),x[j]));x[i]=v;}
        for(unsigned i=0;i<n;++i)out[i*n+col]=x[i];
    }
}
static inline IQ pilot(const IQ* seq,unsigned f,unsigned l){
    if((f&1)!=(l/2))return {0,0};IQ v=seq[f/2];return ((l&1)&&((f/2)&1))?scale(v,-1.f):v;
}
static inline IQ pilot_residual(const IQ* rx,const IQ* ls,const IQ* seq,unsigned t,unsigned r,unsigned F,unsigned R,unsigned L,float beta){
    unsigned q=t/4,n=F/4,q0=q?q-1:q+1,q1=q+1<n?q+1:q-1,base=(t&1)*2;IQ pred={0,0};
    // The estimating pilot pairs are different from the measured pair.
    for(unsigned l=base;l<L&&l<base+2;++l){IQ h=scale(add(ls[(q0*R+r)*L+l],ls[(q1*R+r)*L+l]),.5f);pred=add(pred,mul(h,scale(pilot(seq,t,l),beta)));}
    return sub(rx[t*R+r],pred);
}
__kernel void kernel_main(MimoArg* __UNIFORM__ a){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;auto p=a->p;auto v=a->v;unsigned F=v[0],L=v[1],R=v[2],D=v[3],Q=v[4];
#if STAGE==0
    // One codeword, standard cyclic layer mapping d[L*m+l]. DMRS Type 1 ports 0..3.
    if(i>=(D+1)*F*L)return;unsigned s=i/(F*L),f=(i/L)%F,l=i%L;auto bits=reinterpret_cast<const uint32_t*>(p[0]);auto seq=reinterpret_cast<const IQ*>(p[1]);auto amps=reinterpret_cast<const float*>(p[2]);auto out=reinterpret_cast<IQ*>(p[3]);
    IQ val;if(!s)val=scale(pilot(seq,f,l),a->f[2]);else{unsigned b=((s-1)*F*L+f*L+l)*Q,m0=0,m1=0;if(v[8]){b=((s-1)*F+f)*Q;if(l)bits=reinterpret_cast<const uint32_t*>(p[4]);}for(unsigned j=0;j<Q/2;++j){unsigned z=b+2*j;m0|=((bits[z/32]>>(z%32))&1)<<j;++z;m1|=((bits[z/32]>>(z%32))&1)<<j;}val={amps[m0],amps[m1]};}out[i]=val;
#elif STAGE==1
    // Controlled multi-antenna channel for validation, not the RX estimate.
    if(i>=(D+1)*F*R)return;unsigned s=i/(F*R),f=(i/R)%F,r=i%R;auto x=reinterpret_cast<const IQ*>(p[0]);auto h=reinterpret_cast<const IQ*>(p[1]);auto n=reinterpret_cast<const IQ*>(p[2]);auto out=reinterpret_cast<IQ*>(p[3]);IQ y=n[i];
    for(unsigned l=0;l<L;++l)y=add(y,mul(h[(f*R+r)*L+l],x[(s*F+f)*L+l]));out[i]=y;
#elif STAGE==2
    // FD-OCC separation of consecutive type-1 DMRS pilot pairs.
    if(i>=F/4*R*L)return;unsigned q=i/(R*L),r=(i/L)%R,l=i%L,f=4*q+l/2;auto y=reinterpret_cast<const IQ*>(p[0]);auto seq=reinterpret_cast<const IQ*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);IQ a0=mul(y[f*R+r],conj(seq[f/2])),a1=mul(y[(f+2)*R+r],conj(seq[f/2+1]));out[i]=scale((l&1)?sub(a0,a1):add(a0,a1),.5f*a->f[2]);
#elif STAGE==3
    if(i>=F*R*L)return;unsigned f=i/(R*L),r=(i/L)%R,l=i%L;auto in=reinterpret_cast<const IQ*>(p[0]);auto out=reinterpret_cast<IQ*>(p[1]);unsigned fi=v[7];
    if(fi){
        // Legacy Aerial windowedChEstNoDftSOfdmKernel: per-tone Gold
        // removal, FD-OCC sign, delay centering table, WFreq/WFreq4
        // interpolation, and inverse centering including DMRS grid shift.
        unsigned rb=F/12,fo=fi/2,fin=fi*6,k=f/fin,u=f%fin,last=(rb+fo-1)/fo-1;
        unsigned base=k==0?0:k==last?rb-fi:fo*k-fo/2,filter=k==0?1:k==last?2:0,off=k==0?0:k==last?fin:fin/2,gs=1-l/2;
        if(k==last&&fi==4&&(rb&1))u+=12;
        auto rx=reinterpret_cast<const IQ*>(p[2]);auto seq=reinterpret_cast<const IQ*>(p[3]);auto w=reinterpret_cast<const float*>(p[4]);auto sh=reinterpret_cast<const IQ*>(p[5]);auto un=reinterpret_cast<const IQ*>(p[6]);IQ z={0,0};
        for(unsigned j=0;j<fin;++j){unsigned tone=base*6+j;IQ y=mul(mul(rx[(2*tone+l/2)*R+r],conj(seq[tone])),sh[j]);if((l&1)&&(j&1))y=scale(y,-1.f);z=add(z,scale(y,w[(filter*fin+j)*(fin+1)+u+gs]));}
        out[i]=scale(mul(z,un[off+u+gs]),a->f[2]);
    } else {
        // Linear interpolation of independent pair-center LS values.
        unsigned first=1+l/2;float u=f<first?0.f:float(f-first)*.25f;unsigned q=mn(u,float(F/4-1)),next=q+1<F/4?q+1:q;float w=mn(u-float(q),1.f);if(next==q)w=0;unsigned off=i%(R*L);out[i]=add(scale(in[q*R*L+off],1-w),scale(in[next*R*L+off],w));
    }
#elif STAGE==4
    // Rww from auxiliary noise-only RE observations; <=2 ports can use
    // the unused CDM group; >2 ports can use leave-one-pair-out DMRS
    // residuals with a static-channel noise-variance correction.
    if(i>=R*R)return;unsigned r=i/R,c=i%R,T=v[5];auto rx=reinterpret_cast<const IQ*>(p[0]);auto noise=reinterpret_cast<const IQ*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);IQ sum={0,0};unsigned count=T?T:F/2;
    if(!T&&L>2){auto ls=reinterpret_cast<const IQ*>(p[3]);auto seq=reinterpret_cast<const IQ*>(p[4]);count=F;
        for(unsigned t=0;t<F;++t){unsigned base=(t&1)*2,ports=L-base<2?L-base:2,q=t/4,nn=(q&&q+1<F/4)?2:1;float w=1.f/(1.f+float(ports)/(2*nn));IQ x=pilot_residual(rx,ls,seq,t,r,F,R,L,a->f[2]),y=pilot_residual(rx,ls,seq,t,c,F,R,L,a->f[2]);sum=add(sum,scale(mul(x,conj(y)),w));}
    }else for(unsigned t=0;t<count;++t){auto row=T?noise+t*R:rx+(2*t+1)*R;sum=add(sum,mul(row[r],conj(row[c])));}
    sum=scale(sum,1.f/count);if(r!=c)sum=scale(sum,v[6]?0.f:1.f-a->f[0]);else{sum.r+=a->f[1];sum.i=0;}out[i]=sum;
#elif STAGE==5
    if(i)return;auto Rw=reinterpret_cast<const IQ*>(p[0]);auto Ri=reinterpret_cast<IQ*>(p[1]);hinv<8>(Rw,Ri,R);
#elif STAGE==6
    // One lane per frequency, up to 4 layers / 8 receive antenna ports.
    if(i>=F)return;auto h=reinterpret_cast<const IQ*>(p[0])+i*R*L;auto Ri=reinterpret_cast<const IQ*>(p[1]);auto W=reinterpret_cast<IQ*>(p[2])+i*L*R;auto gain=reinterpret_cast<float*>(p[3])+i*L;auto prec=reinterpret_cast<float*>(p[4])+i*L;auto Eout=reinterpret_cast<IQ*>(p[5])+i*L*L;
    IQ B[4*8],G[4*4],E[4*4];
    for(unsigned l=0;l<L;++l)for(unsigned r=0;r<R;++r){IQ z={0,0};for(unsigned j=0;j<R;++j)z=add(z,mul(conj(h[j*L+l]),Ri[j*R+r]));B[l*R+r]=z;}
    for(unsigned l=0;l<L;++l)for(unsigned k=0;k<L;++k){IQ z={l==k?1.f:0.f,0};for(unsigned r=0;r<R;++r)z=add(z,mul(B[l*R+r],h[r*L+k]));G[l*L+k]=z;}
    hinv<4>(G,E,L);for(unsigned j=0;j<L*L;++j)Eout[j]=E[j];
    for(unsigned l=0;l<L;++l){float err=mx(E[l*L+l].r,1e-7f),g=mx(1.f-err,0.f),lambda=err<1.f?mn(1.f/(1.f-err),10.f):10.f;gain[l]=g;prec[l]=mn(1.f/(lambda*err),10000.f);for(unsigned r=0;r<R;++r){IQ z={0,0};for(unsigned k=0;k<L;++k)z=add(z,mul(E[l*L+k],B[k*R+r]));W[l*R+r]=scale(z,lambda);}}
#elif STAGE==7
    // Bias-corrected MMSE output; max-log LLRs interleaved in codeword order.
    if(i>=D*F*L)return;unsigned s=1+i/(F*L),f=(i/L)%F,l=i%L;auto rx=reinterpret_cast<const IQ*>(p[0]);auto W=reinterpret_cast<const IQ*>(p[1])+(f*L+l)*R;auto prec=reinterpret_cast<const float*>(p[2]);auto amps=reinterpret_cast<const float*>(p[3]);auto sym=reinterpret_cast<IQ*>(p[4]);auto llr=reinterpret_cast<float*>(p[5])+i*Q;IQ z={0,0};
    for(unsigned r=0;r<R;++r)z=add(z,mul(W[r],rx[(s*F+f)*R+r]));sym[i]=z;float pr=prec[f*L+l];
    float* user=nullptr;if(v[8])user=reinterpret_cast<float*>(p[6+l])+((s-1)*F+f)*Q;
    for(unsigned axis=0;axis<2;++axis){float y=axis?z.i:z.r;float low[4],high[4];for(unsigned j=0;j<Q/2;++j)low[j]=high[j]=1e30f;for(unsigned c=0;c<(1u<<(Q/2));++c){float d=y-amps[c];d=d*d;for(unsigned j=0;j<Q/2;++j){float& m=(c&(1u<<j))?high[j]:low[j];m=mn(m,d);}}for(unsigned j=0;j<Q/2;++j){float v0=(high[j]-low[j])*pr;llr[2*j+axis]=v0;if(user)user[2*j+axis]=v0;}}
#else
#error STAGE
#endif
}
