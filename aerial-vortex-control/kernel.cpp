/* SPDX-License-Identifier: Apache-2.0
 * Native control-channel primitives based on Aerial's PUCCH-F0 receive
 * correlator and PRACH correlation / inverse FFT / PDP search sequence.
 */
#include <vx_spawn2.h>
#include <math.h>
#include "args.h"
static inline IQ add(IQ a,IQ b){return {a.r+b.r,a.i+b.i};}
static inline IQ sub(IQ a,IQ b){return {a.r-b.r,a.i-b.i};}
static inline IQ mul(IQ a,IQ b){return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};}
static inline IQ conjmul(IQ a,IQ b){return {a.r*b.r+a.i*b.i,a.i*b.r-a.r*b.i};}
static inline IQ scale(IQ a,float x){return {a.r*x,a.i*x};}
static inline float abs2(IQ a){return a.r*a.r+a.i*a.i;}
static inline unsigned reverse(unsigned n,unsigned bits){unsigned x=0;for(unsigned j=0;j<bits;++j){x=(x<<1)|(n&1u);n>>=1;}return x;}
static inline unsigned crc_step(unsigned r,unsigned b,unsigned width,unsigned poly){unsigned t=((r>>(width-1))^b)&1u;return ((r<<1)&((1u<<width)-1))^(t?poly:0);}
static inline unsigned pc_rotate(unsigned p){return (p>>1)|((p&1u)<<4);}
static inline float minsum(float a,float b){float x=fabsf(a),y=fabsf(b),z=x<y?x:y;return (a<0)!=(b<0)?-z:z;}
// Per-path state consists of one live alpha/beta vector at each tree level.
// The next child vector starts at the end of the parent's vector.
static inline float bit_llr(float* a,const uint8_t* beta,unsigned n,unsigned phi){
    unsigned off=0;for(unsigned size=n;size>1;size>>=1){unsigned h=size/2,next=off+size;
        if((phi&(h-1))==0){bool right=(phi&h)!=0;for(unsigned k=0;k<h;++k){float x=a[off+k],y=a[off+k+h];a[next+k]=right?y+(beta[off+k]?-x:x):minsum(x,y);}}off=next;}return a[off];
}
static inline void commit(uint8_t* beta,unsigned n,unsigned phi,unsigned bit){
    beta[2*n-2]=bit;for(unsigned sz=2;sz<=n;sz<<=1){unsigned h=sz/2,off=2*n-2*sz,child=off+sz;
        if(!(phi&h)){for(unsigned k=0;k<h;++k)beta[off+k]=beta[child+k];break;}
        for(unsigned k=0;k<h;++k){uint8_t r=beta[child+k],l=beta[off+k];beta[off+k]=l^r;beta[off+k+h]=r;}}
}
static inline float pm(float score,float llr,unsigned bit){return score+(((llr<0)!=bool(bit))?fabsf(llr):0.f);}
static inline uint32_t rev32(uint32_t x){x=((x&0x55555555u)<<1)|((x>>1)&0x55555555u);x=((x&0x33333333u)<<2)|((x>>2)&0x33333333u);x=((x&0x0f0f0f0fu)<<4)|((x>>4)&0x0f0f0f0fu);x=((x&0xff00ffu)<<8)|((x>>8)&0xff00ffu);return (x<<16)|(x>>16);}
static inline uint32_t gold32(uint32_t seed,uint32_t a,uint32_t b){uint32_t s=rev32(seed)>>1;s^=(s>>30)^(s>>29)^(s>>28);uint32_t p=0;for(unsigned j=0;j<31;++j){p^=(0u-(s&1u))&b;b=(b<<1)^((0u-((b>>30)&1))&0x8000000fu);s>>=1;}uint32_t v=((rev32(p)>>1)&0x0fffffffu)|(((p&4u)<<26)^((p&0x40000000u)>>2))|(((p&2u)<<28)^((p&0x40000000u)>>1)^(p&0x20000000u))|(((p&1u)<<30)^(p&0x40000000u)^((p&0x20000000u)<<1)^((p&0x10000000u)<<2));return a^(v|(((v^(v>>1)^(v>>2)^(v>>3))&1u)<<31));}
__kernel void kernel_main(Arg* __UNIFORM__ a){unsigned tid=threadIdx.x,nt=blockDim.x,i=blockIdx.x*nt+tid;auto p=a->p;auto v=a->v;
#if STAGE==0
    // PUCCH F0: compact received symbols x antennas x 12 tones; all 12
    // cyclic-shift hypothesis energies are retained for DTX estimation.
    unsigned ns=v[0],nr=v[1];if(i>=ns*12)return;unsigned s=i/12,cs=i%12,u=v[2+s];
    auto iq=reinterpret_cast<const IQ*>(p[0]);auto base=reinterpret_cast<const IQ*>(p[1]);auto phase=reinterpret_cast<const IQ*>(p[2]);auto e=reinterpret_cast<float*>(p[3]);auto power=reinterpret_cast<float*>(p[4]);float z=0,rssi=0;
    for(unsigned r=0;r<nr;++r){IQ val{0,0};for(unsigned k=0;k<12;++k){IQ x=iq[(s*nr+r)*12+k];val=add(val,conjmul(x,mul(base[12*u+k],phase[12*cs+k])));if(!cs)rssi+=abs2(x);}z+=abs2(val);}e[i]=z;if(!cs)power[s]=rssi;
#elif STAGE==1
    // F0: Aerial candidate orders and noiseCorr threshold, one UCI per
    // time/frequency group. All payload decision math stays on device.
    if(i)return;unsigned ns=v[0],nr=v[1],nh=v[2],srflag=v[3],cs0=v[4],n=nh==0?1u:nh==1?(srflag?4u:2u):(srflag?8u:4u);
    auto e=reinterpret_cast<const float*>(p[0]);auto rssi=reinterpret_cast<const float*>(p[1]);auto bits=reinterpret_cast<uint32_t*>(p[2]);auto metrics=reinterpret_cast<float*>(p[3]);
    constexpr unsigned m4[4]={0,9,3,6},m8[8]={0,1,9,10,3,4,6,7};unsigned idx=0;float peak=0,tot=0,power=0;
    for(unsigned s=0;s<ns;++s){power+=rssi[s];for(unsigned k=0;k<12;++k)tot+=e[s*12+k];}
    for(unsigned m=0;m<n;++m){unsigned off=n==1?0:n==2?6*m:n==4?m4[m]:m8[m];float z=0;for(unsigned s=0;s<ns;++s)z+=e[12*s+(v[5+s]+cs0+off)%12];if(z>peak){peak=z;idx=m;}}
    float noise=tot>peak?tot-peak:0,thr=noise*7.7f/sqrtf(float(nr*ns))*a->f[0]/11.f;
    bool ok=peak>thr;unsigned h=0,sr=0;if(ok){if(nh==0)sr=1;else if(nh==1){h=srflag?idx&1u:idx;sr=srflag&&(idx==1||idx==2);}else{h=srflag?idx>>1:idx;sr=srflag&&(idx&1u);}}
    bits[0]=ok;bits[1]=nh?(ok?h&1u:2):0;bits[2]=nh==2?(ok?(h>>1)&1u:2):0;bits[3]=sr;bits[4]=(!ok||peak<=0||(peak-thr)/peak<.1f);bits[5]=idx;
    metrics[0]=peak;metrics[1]=thr;metrics[2]=peak/(ns*nr*144.f);metrics[3]=power/ns;
#elif STAGE==2
    // PRACH correlate with supplied cuPHY-format root refs. Average each
    // coherent repetition group; bit reversal prepares iterative IFFT.
    unsigned l=v[0],nf=v[1],loran=v[2],nr=v[3],roots=v[4],rep=v[5],nc=v[6],kbar=v[7],logn=v[8];
    unsigned row=i/nf,k=i%nf;if(row>=nr*roots*nc)return;unsigned g=row%nc,u=(row/nc)%roots,r=row/(nc*roots);
    auto iq=reinterpret_cast<const IQ*>(p[0]);auto ref=reinterpret_cast<const IQ*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);IQ z{0,0};
    if(k<l){unsigned step=rep/nc,start=g*step,count=g+1==nc?rep-start:step;for(unsigned q=0;q<count;++q)z=add(z,iq[(r*rep+start+q)*loran+kbar+k]);z=conjmul(scale(z,1.f/count),ref[u*l+k]);}
    out[row*nf+reverse(k,logn)]=z;
#elif STAGE==3
    // Replaces cuFFTDx inverse FFT. One CTA per antenna/root/group; shared
    // radix-2 butterfly, unnormalised inverse transform (cuFFTDx convention).
    unsigned nf=v[1];auto io=reinterpret_cast<IQ*>(p[0])+blockIdx.x*nf;auto tw=reinterpret_cast<const IQ*>(p[1]);auto sh=reinterpret_cast<IQ*>(__local_mem());
    for(unsigned k=tid;k<nf;k+=nt)sh[k]=io[k];__syncthreads();
    for(unsigned m=2;m<=nf;m*=2){unsigned h=m/2;for(unsigned j=tid;j<nf/2;j+=nt){unsigned k=j%h,base=(j/h)*m+k;IQ x=sh[base],y=mul(sh[base+h],tw[k*(nf/m)]);sh[base]=add(x,y);sh[base+h]=sub(x,y);}__syncthreads();}
    for(unsigned k=tid;k<nf;k+=nt)io[k]=sh[k];
#elif STAGE==4
    // PRACH PDP per antenna and preamble: exact Aerial unrestricted-zone
    // addressing, non-coherent power averaging and peak location.
    unsigned l=v[0],nf=v[1],nr=v[3],roots=v[4],nc=v[6],ncs=v[9];if(i>=nr*64)return;unsigned r=i/64,pb=i%64,nzone=l/ncs,u=pb/nzone;
    auto in=reinterpret_cast<const IQ*>(p[0]);auto out=reinterpret_cast<Pdp*>(p[1]);unsigned z=(ncs*nf+l-1)/l,shift=((pb%nzone)*ncs*nf+l-1)/l,gap=nf/l;
    float sum=0,peak=0;int best=0;for(unsigned k=0;k<z;++k){unsigned at=(nf-shift+k-gap)&(nf-1);float pwr=0;for(unsigned g=0;g<nc;++g)pwr+=abs2(scale(in[((r*roots+u)*nc+g)*nf+at],1.f/l));pwr/=nc;sum+=pwr;if(pwr>peak){peak=pwr;best=int(k);}}
    out[i]={sum/z,peak,best-int(gap)};
#elif STAGE==5
    // PRACH RSSI per Rx antenna, over actual O-RAN frequency input.
    unsigned nr=v[3],n=v[2]*v[5];if(i>=nr)return;auto in=reinterpret_cast<const IQ*>(p[0]);auto out=reinterpret_cast<float*>(p[1]);float z=0;for(unsigned j=0;j<n;++j)z+=abs2(in[i*n+j]);out[i]=z/n;
#elif STAGE==6
    // Two-pass PRACH threshold and report, average peaks over antennas.
    if(i)return;unsigned nr=v[3];auto in=reinterpret_cast<const Pdp*>(p[0]);auto rss=reinterpret_cast<const float*>(p[1]);auto avg=reinterpret_cast<Pdp*>(p[2]);auto out=reinterpret_cast<uint32_t*>(p[3]);auto metrics=reinterpret_cast<float*>(p[4]);float p1=0,rssi=0;
    for(unsigned r=0;r<nr;++r)rssi+=rss[r];rssi/=nr;
    for(unsigned b=0;b<64;++b){float mean=0,peak=0,maxv=-1;int loc=0;for(unsigned r=0;r<nr;++r){Pdp x=in[r*64+b];mean+=x.mean;peak+=x.peak;if(x.peak>maxv){loc=x.loc;maxv=x.peak;}}avg[b]={mean/nr,peak/nr,loc};p1+=mean/nr;}p1/=64;
    float p2=0,t0=a->f[0];unsigned nn=0;for(unsigned b=0;b<64;++b)if(avg[b].peak<p1*t0){p2+=avg[b].mean;++nn;}p2=nn?p2/nn:0;float minthr=(rssi>1?1:rssi)*.01f,thr=p2*t0>minthr?p2*t0:minthr;
    unsigned count=0;for(unsigned b=0;b<64;++b){if(avg[b].peak>thr)out[1+count++]=b;}out[0]=count;metrics[0]=rssi;metrics[1]=p1;metrics[2]=p2;metrics[3]=thr;
#elif STAGE==7
    // Polar input placement, CRC/PC and butterfly transform, one CTA/CW.
    unsigned cw=blockIdx.x,n=v[1],A=v[2],width=v[5],poly=v[6];if(cw>=v[0])return;
    auto in=reinterpret_cast<const uint8_t*>(p[0])+cw*A;auto types=reinterpret_cast<const uint8_t*>(p[1]);auto out=reinterpret_cast<uint8_t*>(p[2])+cw*n;auto sh=reinterpret_cast<uint8_t*>(__local_mem());
    if(!tid){unsigned crc=0,j=0,reg=0;for(unsigned k=0;k<A;++k)crc=crc_step(crc,in[k],width,poly);
        for(unsigned k=0;k<n;++k){reg=pc_rotate(reg);uint8_t b=0;if(types[k]==1){b=j<A?in[j]:(crc>>(A+width-1-j))&1u;++j;reg^=b;}else if(types[k]==2)b=reg&1u;sh[k]=b;}}
    __syncthreads();for(unsigned step=1;step<n;step<<=1){for(unsigned k=tid;k<n/2;k+=nt){unsigned j=(k/step)*2*step+k%step;sh[j]^=sh[j+step];}__syncthreads();}
    for(unsigned k=tid;k<n;k+=nt)out[k]=sh[k];
#elif STAGE==8
    // Sub-block interleaving, bit selection and uplink triangular interleaving.
    unsigned n=v[1],E=v[3];if(i>=v[0]*E)return;auto x=reinterpret_cast<const uint8_t*>(p[0]);auto map=reinterpret_cast<const uint32_t*>(p[1]);auto o=reinterpret_cast<uint8_t*>(p[2]);o[i]=x[(i/E)*n+map[i%E]];
#elif STAGE==9
    // Inverse mapping/summation; known-shortened bits default to strong +LLR.
    unsigned n=v[1],E=v[3];if(i>=v[0]*n)return;unsigned cw=i/n,k=i%n;
    auto in=reinterpret_cast<const float*>(p[0]);auto offsets=reinterpret_cast<const uint32_t*>(p[1]);auto indices=reinterpret_cast<const uint32_t*>(p[2]);auto init=reinterpret_cast<const float*>(p[3]);auto out=reinterpret_cast<float*>(p[4]);float z=init[k];
    for(unsigned j=offsets[k];j<offsets[k+1];++j)z+=in[cw*E+indices[j]];out[i]=z;
#elif STAGE==10
    // Successive-cancellation list (L=1,2,4,8), min-sum path metric, CRC
    // candidate selection. Distinct global workspaces make CWs parallel.
    unsigned n=v[1],A=v[2],L=v[4],width=v[5],poly=v[6];if(i>=v[0])return;unsigned slots=2*L;
    auto in=reinterpret_cast<const float*>(p[0])+i*n;auto type=reinterpret_cast<const uint8_t*>(p[1]);auto alpha=reinterpret_cast<float*>(p[2])+i*slots*2*n;auto beta=reinterpret_cast<uint8_t*>(p[3])+i*slots*2*n;auto u=reinterpret_cast<uint8_t*>(p[4])+i*slots*n;auto out=reinterpret_cast<uint8_t*>(p[5])+i*A;auto stats=reinterpret_cast<float*>(p[6])+i*3;
    for(unsigned k=0;k<2*n;++k){alpha[k]=k<n?in[k]:0;beta[k]=0;}for(unsigned k=0;k<n;++k)u[k]=0;
    unsigned bank=0,count=1,pc[8]={};float scores[8]={};
    for(unsigned phi=0;phi<n;++phi){float ll[8];for(unsigned j=0;j<count;++j){unsigned s=bank*L+j;ll[j]=bit_llr(alpha+s*2*n,beta+s*2*n,n,phi);pc[j]=pc_rotate(pc[j]);}
        if(type[phi]!=1||L==1){for(unsigned j=0;j<count;++j){unsigned s=bank*L+j,b=type[phi]==2?(pc[j]&1u):(type[phi]==1&&ll[j]<0);if(type[phi]==1)pc[j]^=b;scores[j]=pm(scores[j],ll[j],b);u[s*n+phi]=b;commit(beta+s*2*n,n,phi,b);}continue;}
        float cand[16];bool chosen[16]={};for(unsigned j=0;j<count;++j){cand[2*j]=pm(scores[j],ll[j],0);cand[2*j+1]=pm(scores[j],ll[j],1);}unsigned next=2*count<L?2*count:L;unsigned nextpc[8];float nextscore[8];
        for(unsigned j=0;j<next;++j){unsigned best=0;float val=1e30f;for(unsigned q=0;q<2*count;++q)if(!chosen[q]&&cand[q]<val){val=cand[q];best=q;}chosen[best]=true;unsigned src=bank*L+best/2,dst=(1-bank)*L+j,bit=best&1;
            for(unsigned k=0;k<2*n;++k){alpha[dst*2*n+k]=alpha[src*2*n+k];beta[dst*2*n+k]=beta[src*2*n+k];}
            for(unsigned k=0;k<n;++k)u[dst*n+k]=u[src*n+k];u[dst*n+phi]=bit;commit(beta+dst*2*n,n,phi,bit);nextpc[j]=pc[best/2]^bit;nextscore[j]=val;}
        bank=1-bank;count=next;for(unsigned j=0;j<count;++j){pc[j]=nextpc[j];scores[j]=nextscore[j];}
    }
    unsigned best=0,valid=0,has=0;uint32_t rem[8];float min=1e30f,minvalid=1e30f;
    for(unsigned j=0;j<count;++j){unsigned s=bank*L+j,r=0;for(unsigned k=0;k<n;++k)if(type[k]==1)r=crc_step(r,u[s*n+k],width,poly);rem[j]=r;if(scores[j]<min){min=scores[j];best=j;}if(!r&&scores[j]<minvalid){has=1;valid=j;minvalid=scores[j];}}
    if(has)best=valid;unsigned s=bank*L+best,j=0;for(unsigned k=0;k<n&&j<A;++k)if(type[k]==1)out[j++]=u[s*n+k];stats[0]=has;stats[1]=scores[best];stats[2]=rem[best];
#elif STAGE==11
    // PUCCH F1: remove base sequence, cyclic shift and time OCC. Center
    // the DMRS before invoking the original frequency-domain filter.
    unsigned ns=v[0],nr=v[1],u=v[2];if(i>=ns*nr*12)return;unsigned sym=i/(nr*12),k=i%12;
    auto x=reinterpret_cast<const IQ*>(p[0]);auto base=reinterpret_cast<const IQ*>(p[1]);auto phase=reinterpret_cast<const IQ*>(p[2]);auto shift=reinterpret_cast<const IQ*>(p[3]);auto occ=reinterpret_cast<const IQ*>(p[4]);auto cs=reinterpret_cast<const uint32_t*>(p[5]);auto out=reinterpret_cast<IQ*>(p[6]);
    IQ w=mul(base[u*12+k],phase[12*k+cs[sym]]);w=mul(w,occ[sym]);if(!(sym&1))w=mul(w,shift[k]);out[i]=mul(x[i],w);
#elif STAGE==12
    // Wf(12x12) * centered pilots * Wt, using native FP32 accumulator.
    unsigned ns=v[0],nr=v[1],dm=(ns+1)/2,da=ns/2;if(i>=da*nr*12)return;unsigned sym=i/(nr*12),r=(i/12)%nr,k=i%12;
    auto x=reinterpret_cast<const IQ*>(p[0]);auto wf=reinterpret_cast<const float*>(p[1]);auto wt=reinterpret_cast<const float*>(p[2]);auto shift=reinterpret_cast<const IQ*>(p[3]);auto out=reinterpret_cast<IQ*>(p[4]);IQ h{0,0};
    for(unsigned j=0;j<dm;++j){IQ z{0,0};for(unsigned t=0;t<12;++t)z=add(z,scale(x[(2*j*nr+r)*12+t],wf[k*12+t]));h=add(h,scale(z,wt[j*da+sym]));}out[i]=conjmul(h,shift[k]);
#elif STAGE==13
    // MRC/QAM decision, original noise-isolation and DTX threshold for one
    // non-hopping UCI. All arithmetic for estimates and payload runs here.
    if(i)return;unsigned ns=v[0],nr=v[1],dm=(ns+1)/2,da=ns/2,nh=v[3],srflag=v[4];
    auto iq=reinterpret_cast<const IQ*>(p[0]);auto x=reinterpret_cast<const IQ*>(p[1]);auto h=reinterpret_cast<const IQ*>(p[2]);auto w=reinterpret_cast<const float*>(p[3]);auto s=reinterpret_cast<const IQ*>(p[4]);auto bits=reinterpret_cast<uint32_t*>(p[5]);auto out=reinterpret_cast<float*>(p[6]);
    IQ q{0,0},corr{0,0};float sig=0,noise=0,rssi=0;
    for(unsigned r=0;r<nr;++r){IQ z{0,0};for(unsigned j=0;j<dm;++j){unsigned base=(2*j*nr+r)*12;
            for(unsigned k=0;k<12;++k){rssi+=abs2(iq[base+k]);IQ v0=conjmul(x[base+k],s[k]);z=add(z,v0);if(k+1<12)corr=add(corr,conjmul(conjmul(x[base+k+1],s[k+1]),v0));}
            for(unsigned b=0;b<8;++b){IQ n{0,0};for(unsigned k=0;k<12;++k)n=add(n,scale(x[base+k],w[b*12+k]));noise+=abs2(n);}}
        sig+=abs2(scale(z,1.f/(dm*12)));
        for(unsigned j=0;j<da;++j){for(unsigned k=0;k<12;++k)q=add(q,conjmul(x[((2*j+1)*nr+r)*12+k],h[(j*nr+r)*12+k]));}}
    float power=rssi/(dm*nr*12),peak=abs2(q),coef=nr<3?31.f/3:nr<6?23.5f:92.5f,thr=powf(power,1.88f)*coef*a->f[0];if(thr<1e-16f)thr=1e-16f;bool ok=peak>thr;
    unsigned harq=nh==1?(q.r+q.i<=0):nh==2?((q.r<=0)?1u:0u)|((q.i<=0)?2u:0u):0u,sr=ok&&(nh?srflag:q.r>0);
    bits[0]=ok;bits[1]=nh?(ok?harq&1u:2):0;bits[2]=nh==2?(ok?(harq>>1)&1u:2):0;bits[3]=sr;bits[4]=!ok||(peak-thr)/peak<.1f;
    out[0]=q.r;out[1]=q.i;out[2]=thr;out[3]=sig/nr;out[4]=rssi/dm;out[5]=noise/(dm*nr*8);out[6]=ok?-159154.943091895f*atan2f(corr.i,corr.r)/a->f[1]:0;out[7]=power;
#elif STAGE==14
    // Downlink polar: CRC24C (DCI preloads 24 ones and masks with RNTI;
    // PBCH uses zero initialization), 164-entry information interleaver.
    unsigned N=v[1],A=v[2],cw=blockIdx.x;if(cw>=v[0])return;auto x=reinterpret_cast<const uint8_t*>(p[0])+cw*A;auto place=reinterpret_cast<const uint32_t*>(p[1]);auto out=reinterpret_cast<uint8_t*>(p[2])+cw*N;auto sh=reinterpret_cast<uint8_t*>(__local_mem());
    if(!tid){unsigned crc=0;constexpr unsigned poly=0xb2b117;for(unsigned j=0;j<(v[5]?24u:0u);++j)crc=crc_step(crc,1,24,poly);for(unsigned j=0;j<A;++j)crc=crc_step(crc,x[j],24,poly);crc^=v[6];for(unsigned j=0;j<N;++j){unsigned k=place[j];sh[j]=k==0xffffffffu?0:k<A?x[k]:(crc>>(A+23-k))&1u;}}
    __syncthreads();for(unsigned step=1;step<N;step<<=1){for(unsigned k=tid;k<N/2;k+=nt){unsigned j=(k/step)*step*2+k%step;sh[j]^=sh[j+step];}__syncthreads();}for(unsigned k=tid;k<N;k+=nt)out[k]=sh[k];
#elif STAGE==15
    // Generic Gold word generation used by PDCCH and PBCH/DMRS. Seeds and
    // aligned word offsets are configuration; all sequence bits computed here.
    unsigned words=v[1];if(i>=v[0]*words)return;unsigned r=i/words,w=i%words;auto seed=reinterpret_cast<const uint32_t*>(p[0]);auto offset=reinterpret_cast<const uint32_t*>(p[1]);auto lut=reinterpret_cast<const uint32_t*>(p[2]);auto out=reinterpret_cast<uint32_t*>(p[3]);unsigned n=offset[r]+w;out[i]=gold32(seed[r],lut[2*n],lut[2*n+1]);
#elif STAGE==16
    // One entry per allocated RE: output offset, Gold row, bit offset,
    // rate-matched input bit offset or 0xffffffff (DMRS).
    if(i>=v[0])return;auto map=reinterpret_cast<const uint32_t*>(p[0])+4*i;auto gold=reinterpret_cast<const uint32_t*>(p[1]);auto bits=reinterpret_cast<const uint8_t*>(p[2]);auto grid=reinterpret_cast<IQ*>(p[3]);uint32_t z=gold[map[1]*v[1]+map[2]/32]>>(map[2]%32);unsigned x=z&1u,y=(z>>1)&1u;bool data=map[3]!=0xffffffffu;if(data){x^=bits[map[3]];y^=bits[map[3]+1];}float b=.7071067811865475f*a->f[data?0:1];grid[map[0]]={x?-b:b,y?-b:b};
#elif STAGE==17
    // SSB synchronization signals mapped to the same 127 RE positions
    // as Aerial ssbModTfSigKernel; no write to unallocated resources.
    if(i>=127)return;unsigned n=v[0],nid=v[1],f0=v[2],t0=v[3],nid1=nid/3,nid2=nid%3,m0=nid1/112*15+5*nid2,m1=nid1%112;
    auto seq=reinterpret_cast<const uint8_t*>(p[0]);auto grid=reinterpret_cast<IQ*>(p[1]);float b=a->f[0]*(1-2*int(seq[(i+43*nid2)%127]));unsigned j=t0*n+f0+56+i;grid[j]={b,0};float c=a->f[1]*(1-2*int(seq[127+(i+m0)%127]))*(1-2*int(seq[254+(i+m1)%127]));grid[j+2*n]={c,0};
#elif STAGE==18
    // PUCCH F2 LS pilots: DMRS on tones 1,4,7,10 per PRB.
    unsigned ns=v[0],nr=v[1],F=12*v[2],N=F/3,words=v[3];if(i>=ns*nr*N)return;unsigned sym=i/(nr*N),r=(i/N)%nr,k=i%N;
    auto in=reinterpret_cast<const IQ*>(p[0]);auto gold=reinterpret_cast<const uint32_t*>(p[1]);auto pilot=reinterpret_cast<IQ*>(p[2]);auto ls=reinterpret_cast<IQ*>(p[3]);unsigned b=8*v[4+sym]+2*k,z=gold[(sym+1)*words+b/32]>>(b%32);constexpr float h=.70703125f;IQ x={(z&1)?-h:h,(z&2)?-h:h};if(!r)pilot[sym*N+k]=x;ls[i]=conjmul(in[(sym*nr+r)*F+3*k+1],x);
#elif STAGE==19
    // Original Aerial W1/W2/W3 or W4 4PRB blocks, including the shifted
    // final block that overwrites the overlapping frequency estimates.
    unsigned ns=v[0],nr=v[1],rb=v[2],F=12*rb,N=F/3;if(i>=ns*nr*F)return;unsigned f=i%F,base=i/F*N,cols=rb<4?N:16,start=0,row=f;
    if(rb>=4){unsigned b=f/48;unsigned last=rb/4;if(rb%4&&f>=F-48)start=N-16;else start=b*16;row=f-3*start;}
    auto in=reinterpret_cast<const IQ*>(p[0]);auto w=reinterpret_cast<const IQ*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);IQ z{0,0};for(unsigned k=0;k<cols;++k)z=add(z,mul(w[row*cols+k],in[base+start+k]));out[i]=z;
#elif STAGE==20
    // F2 residual-noise estimation and original 3/1.75 bias correction.
    if(i)return;unsigned ns=v[0],nr=v[1],F=12*v[2],N=F/3;auto in=reinterpret_cast<const IQ*>(p[0]);auto pilot=reinterpret_cast<const IQ*>(p[1]);auto h=reinterpret_cast<const IQ*>(p[2]);auto ls=reinterpret_cast<const IQ*>(p[3]);auto out=reinterpret_cast<float*>(p[4]);float signal=0,noise=0,rssi=0;IQ corr{0,0};
    for(unsigned s=0;s<ns;++s)for(unsigned r=0;r<nr;++r){unsigned b=(s*nr+r)*F;for(unsigned k=0;k<F;++k){signal+=abs2(h[b+k]);rssi+=abs2(in[b+k]);}for(unsigned k=0;k<N;++k)noise+=abs2(sub(in[b+3*k+1],mul(pilot[s*N+k],h[b+3*k+1])));for(unsigned k=0;k<3;++k){unsigned j=(s*nr+r)*N+k;corr=add(corr,conjmul(ls[j],ls[j+1]));}}
    signal/=ns*nr*F;noise/=ns*nr*N;float bias=noise*(3.f/1.75f),n=bias>1e-10f?bias:1e-10f;out[0]=noise;out[1]=n;out[2]=signal;out[3]=rssi/ns;out[4]=159154.943091895f*atan2f(corr.i,corr.r)/(3.f*a->f[0]);
#elif STAGE==21
    // F2 channel compensation, LLR and Gold descrambling.
    unsigned ns=v[0],nr=v[1],F=12*v[2],D=F*2/3,words=v[3];if(i>=ns*D)return;unsigned sym=i/D,k=i%D,sc=3*(k/2)+2*(k%2);auto in=reinterpret_cast<const IQ*>(p[0]);auto h=reinterpret_cast<const IQ*>(p[1]);auto noise=reinterpret_cast<const float*>(p[2]);auto gold=reinterpret_cast<const uint32_t*>(p[3]);auto out=reinterpret_cast<float*>(p[4]);IQ z{0,0};for(unsigned r=0;r<nr;++r){unsigned j=(sym*nr+r)*F+sc;z=add(z,conjmul(in[j],h[j]));}float t=2/noise[1];unsigned b=i*2,g=gold[b/32]>>(b%32);out[b]=(g&1)?-z.r*t:z.r*t;out[b+1]=(g&2)?-z.i*t:z.i*t;
#elif STAGE==22
    // RM rate recovery, same Aerial scaling and clipping (512-thread
    // original normalization retained for numerical semantics).
    unsigned E=v[1],B=v[0];if(i>=32*B)return;unsigned cw=i/32,k=i%32;auto in=reinterpret_cast<const float*>(p[0]);auto out=reinterpret_cast<float*>(p[1]);unsigned scaleN=(E+511)/512;if(scaleN<10)scaleN=10;float s=0;for(unsigned j=k;j<E;j+=32){s+=in[cw*E+j]/scaleN;s=s>50?50:s< -50?-50:s;}out[i]=s;
#elif STAGE==23
    unsigned E=v[1],K=v[2],C=1u<<K,N=E<32?E:32;if(i>=v[0]*C)return;auto llr=reinterpret_cast<const float*>(p[0]);auto code=reinterpret_cast<const uint32_t*>(p[1]);auto out=reinterpret_cast<float*>(p[2]);const float* x=llr+(i/C)*32;uint32_t m=code[i%C];float s=0;for(unsigned k=0;k<N;++k)s+=((m>>(31-k))&1u)?-x[k]:x[k];out[i]=s;
#elif STAGE==24
    unsigned C=1u<<v[2];if(i>=v[0])return;auto in=reinterpret_cast<const float*>(p[0])+i*C;auto idx=reinterpret_cast<uint32_t*>(p[1]);auto metric=reinterpret_cast<float*>(p[2]);float best=-1e30f;unsigned k=0;for(unsigned j=0;j<C;++j)if(in[j]>best){best=in[j];k=j;}idx[i]=k;metric[i]=best;
#elif STAGE==25
    // Simplex for one/two information bits, including Qm-dependent
    // repetition/placeholder layout of the original cuPHY decoder.
    unsigned E=v[1],K=v[2],qm=v[3];if(i>=v[0])return;auto x=reinterpret_cast<const float*>(p[0])+i*E;auto out=reinterpret_cast<uint32_t*>(p[1]);auto conf=reinterpret_cast<float*>(p[2]);float c[3]={},pwr=0;unsigned n=0;
    if(K==1){for(unsigned j=0;j<E;++j)if(qm<3||j%qm<2){c[0]+=x[j];pwr+=x[j]*x[j];++n;}out[i]=c[0]<0;conf[i]=pwr>0?fabsf(c[0])/sqrtf(n*pwr):0;}
    else{if(qm==1){for(unsigned j=0;j<E;++j){c[j%3]+=x[j];pwr+=x[j]*x[j];++n;}}else{for(unsigned j=0;j<E/qm;++j){constexpr unsigned z[3][2]={{0,1},{2,0},{1,2}};for(unsigned k=0;k<2;++k){float s=x[j*qm+k];c[z[j%3][k]]+=s;pwr+=s*s;++n;}}}float cost[4]={0,c[0]+c[2],c[1]+c[2],c[0]+c[1]};unsigned best=0;for(unsigned j=1;j<4;++j)if(cost[j]<cost[best])best=j;out[i]=best;conf[i]=pwr>0?(c[0]+c[1]+c[2]-2*cost[best])/sqrtf(n*pwr):0;}
#elif STAGE==26
    // F3 low-PAPR DMRS and LS. No group/sequence hopping: the cyclic
    // shift comes from original Gold scheduling and is applied per DMRS.
    unsigned nr=v[1],F=v[2],nd=v[3],u=v[5],prime=v[6],root=v[7];if(i>=nd*F)return;unsigned s=i/F,k=i%F;
    auto in=reinterpret_cast<const IQ*>(p[0]);auto dm=reinterpret_cast<const uint32_t*>(p[1]);auto cs=reinterpret_cast<const uint32_t*>(p[2]);auto phi=reinterpret_cast<const int8_t*>(p[3]);auto phase=reinterpret_cast<const IQ*>(p[4]);auto pilot=reinterpret_cast<IQ*>(p[5]);auto ls=reinterpret_cast<IQ*>(p[6]);IQ x;
    if(F<36){int t=phi[u*F+k];float r=(t==1||t==-1)?.70703125f:-.70703125f;float q=t>0?.70703125f:-.70703125f;x={r,q};}
    else{unsigned m=k%prime,z=((root*m)%(2*prime)*(m+1))%(2*prime);float a=-3.14159265358979323846f*z/prime;x={cosf(a),sinf(a)};}
    x=mul(x,phase[(cs[dm[s]]%12)*12+(k%12)]);pilot[i]=x;
    for(unsigned r=0;r<nr;++r)ls[(s*nr+r)*F+k]=conjmul(in[(dm[s]*nr+r)*F+k],x);
#elif STAGE==27
    // F3 frequency-domain W1/W2/W3/W4 filtering (full 4-PRB blocks).
    unsigned nr=v[1],F=v[2],nd=v[3];if(i>=nd*nr*F)return;unsigned k=i%F,cols=F<48?F:48,start=k/cols*cols,row=k%cols,base=(i/F)*F+start;auto in=reinterpret_cast<const IQ*>(p[0]);auto w=reinterpret_cast<const IQ*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);IQ z{0,0};for(unsigned j=0;j<cols;++j)z=add(z,mul(w[row*cols+j],in[base+j]));out[i]=z;
#elif STAGE==28
    // F3 noise power, 0.5 dB filter bias, and adjacent-subcarrier TA.
    if(i)return;unsigned nr=v[1],F=v[2],nd=v[3];auto in=reinterpret_cast<const IQ*>(p[0]);auto dm=reinterpret_cast<const uint32_t*>(p[1]);auto pilot=reinterpret_cast<const IQ*>(p[2]);auto h=reinterpret_cast<const IQ*>(p[3]);auto out=reinterpret_cast<float*>(p[4]);float power=0,noise=0,rssi=0;IQ corr{0,0};
    for(unsigned s=0;s<nd;++s)for(unsigned r=0;r<nr;++r)for(unsigned k=0;k<F;++k){unsigned i=(s*nr+r)*F+k;IQ x=in[(dm[s]*nr+r)*F+k],z=h[i];rssi+=abs2(x);power+=abs2(z);noise+=abs2(sub(x,mul(pilot[s*F+k],z)));if(k+1<F)corr=add(corr,conjmul(h[i+1],z));}
    unsigned n=nd*nr*F;noise=noise/n*1.1220184543f;out[0]=noise>1e-10f?noise:1e-10f;out[1]=power/n;out[2]=rssi/nd;out[3]=-159154.943091895f*atan2f(corr.i,corr.r)/a->f[0];
#elif STAGE==29
    // F3 original equalizer: aggregate antenna conjugate products, use
    // the first/middle DMRS or two-DMRS average within each half.
    unsigned nr=v[1],F=v[2],nd=v[3],na=v[4];if(i>=na*F)return;unsigned s=i/F,k=i%F,hidx=(s<na/2||nd==1)?0:nd/2;
    auto in=reinterpret_cast<const IQ*>(p[0]);auto da=reinterpret_cast<const uint32_t*>(p[1]);auto h=reinterpret_cast<const IQ*>(p[2]);auto noise=reinterpret_cast<const float*>(p[3]);auto out=reinterpret_cast<IQ*>(p[4]);IQ accum{0,0};float ch=0;
    for(unsigned r=0;r<nr;++r){IQ x=h[(hidx*nr+r)*F+k];if(nd==4)x=scale(add(x,h[((hidx+1)*nr+r)*F+k]),.5f);ch+=abs2(x);accum=add(accum,conjmul(in[(da[s]*nr+r)*F+k],x));}float z=noise[0];out[i]=scale(accum,(1+z)/(ch+z));
#elif STAGE==30
    // F3 inverse DFT with unitary normalization. Twiddle vectors are
    // static factors; recurrence mirrors Aerial's original IDFT.
    unsigned F=v[2],na=v[4];if(i>=na*F)return;unsigned s=i/F,k=i%F;auto in=reinterpret_cast<const IQ*>(p[0]);auto tw=reinterpret_cast<const IQ*>(p[1]);auto out=reinterpret_cast<IQ*>(p[2]);IQ z{0,0},w{1,0},step=tw[k];for(unsigned n=0;n<F;++n){z=add(z,mul(in[s*F+n],w));w=mul(w,step);}out[i]=scale(z,1.f/sqrtf(float(F)));
#elif STAGE==31
    // F3 QPSK/pi/2-BPSK soft demodulation and descrambling.
    unsigned F=v[2],na=v[4],qm=v[8];if(i>=na*F*qm)return;auto in=reinterpret_cast<const IQ*>(p[0]);auto gold=reinterpret_cast<const uint32_t*>(p[1]);auto noise=reinterpret_cast<const float*>(p[2]);auto out=reinterpret_cast<float*>(p[3]);unsigned k=i/qm;IQ q=in[k];float s=qm==1?1.41421356237f*((k&1)?q.i-q.r:q.r+q.i):2*((i&1)?q.i:q.r);if((gold[i/32]>>(i%32))&1u)s=-s;out[i]=s/noise[0];
#else
#error STAGE must be 0..31
#endif
}
