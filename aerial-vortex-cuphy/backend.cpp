#include "cuphy_vortex.h"
#include "../aerial-pusch-frontend/args.h"
#include "../aerial-pusch-symbol/args.h"
#include "../aerial-pusch-decoder/args.h"
#include "../aerial-pusch-tx-encoder/args.h"
#include "pdsch_args.h"
#include <vortex2.h>
#include <VX_types.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr unsigned F=600,CARRIER=1272,SYM=13,RE=6900,LLR=27600,GW=863,NP=300,Z=352,N=68*Z,KP=7464,E=13800,A=14856;
constexpr unsigned IQ_BYTES=14*CARRIER*4,TB_BYTES=A/8;
constexpr unsigned DMRS_MASK=(1u<<0)|(1u<<5)|(1u<<10);
struct Failure{cuphyStatus_t code;};
void require(bool condition,cuphyStatus_t code=CUPHY_STATUS_INVALID_ARGUMENT){if(!condition)throw Failure{code};}
void vx_check(vx_result_t x,const char* name){if(x!=VX_SUCCESS){std::fprintf(stderr,"Vortex backend: %s: %s\n",name,vx_result_string(x));throw Failure{CUPHY_STATUS_INTERNAL_ERROR};}}
#define VX(x) vx_check((x),#x)
template<class F>cuphyStatus_t handle(F&& f){try{f();return CUPHY_STATUS_SUCCESS;}catch(const Failure& e){return e.code;}catch(const std::bad_alloc&){return CUPHY_STATUS_ALLOC_FAILED;}catch(const std::exception& e){std::fprintf(stderr,"Vortex backend: %s\n",e.what());return CUPHY_STATUS_INTERNAL_ERROR;}catch(...){return CUPHY_STATUS_INTERNAL_ERROR;}}
template<class T>std::vector<T> file(const std::string& path,size_t n){std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f||f.tellg()!=std::streamoff(n*sizeof(T)))throw std::runtime_error("invalid asset "+path);std::vector<T> v(n);f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T));if(!f)throw std::runtime_error("asset read failed");return v;}
void wait(vx_event_h e){auto r=vx_event_wait_value(e,1,VX_TIMEOUT_INFINITE);auto r2=vx_event_release(e);VX(r);VX(r2);}
struct Context{
    vx_device_h d=nullptr;vx_queue_h q=nullptr;
    ~Context(){if(q)vx_queue_release(q);if(d)vx_device_release(d);}
    void open(){VX(vx_device_open(0,&d));vx_queue_info_t qi={sizeof(qi),nullptr,VX_QUEUE_PRIORITY_NORMAL,0};VX(vx_queue_create(d,&qi,&q));}
};
struct Buffer{
    vx_buffer_h h=nullptr;uint64_t addr=0;size_t size=0;
    ~Buffer(){if(h)vx_buffer_release(h);}
    void init(vx_device_h d,size_t n){size=n;VX(vx_buffer_create(d,n,VX_MEM_READ|VX_MEM_WRITE,&h));VX(vx_buffer_address(h,&addr));}
    void upload(vx_queue_h q,const void* p,size_t n){require(p&&n==size);vx_event_h e;VX(vx_enqueue_write(q,h,0,p,n,0,nullptr,&e));wait(e);}
    void download(vx_queue_h q,void* p,size_t n){require(p&&n==size);vx_event_h e;VX(vx_enqueue_read(q,p,h,0,n,0,nullptr,&e));wait(e);}
    template<class T>void upload(vx_queue_h q,const std::vector<T>& p){upload(q,p.data(),p.size()*sizeof(T));}
    template<class T>std::vector<T> read(vx_queue_h q){std::vector<T> v(size/sizeof(T));download(q,v.data(),size);return v;}
};
struct Kernel{
    vx_module_h m=nullptr;vx_kernel_h k=nullptr;
    ~Kernel(){if(k)vx_kernel_release(k);if(m)vx_module_release(m);}
    void load(vx_device_h d,const std::string& path){VX(vx_module_load_file(d,path.c_str(),&m));VX(vx_module_get_kernel(m,"main",&k));}
    template<class Args>void run(vx_queue_h q,const Args& a,unsigned n,unsigned nt,unsigned local){vx_launch_info_t l{};l.struct_size=sizeof(l);l.kernel=k;l.args_host=&a;l.args_size=sizeof(a);l.ndim=1;l.grid_dim[0]=n;l.block_dim[0]=nt;l.lmem_size=local;vx_event_h e;VX(vx_enqueue_launch(q,&l,0,nullptr,&e));wait(e);}
};
struct Count{uint64_t c=0,i=0;};
std::vector<Count> count(vx_device_h d,unsigned n){std::vector<Count> v(n);for(unsigned k=0;k<n;++k){VX(vx_device_mpm_query(d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MCYCLE,k,&v[k].c));VX(vx_device_mpm_query(d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MINSTRET,k,&v[k].i));}return v;}
Count delta(const std::vector<Count>& a,const std::vector<Count>& b){Count s;for(size_t k=0;k<a.size();++k){require(b[k].c>=a[k].c&&b[k].i>=a[k].i,CUPHY_STATUS_INTERNAL_ERROR);s.c=std::max(s.c,b[k].c-a[k].c);s.i+=b[k].i-a[k].i;}return s;}
float f16(uint16_t x){unsigned e=(x>>10)&31,m=x&1023;float v=e==0?std::ldexp(float(m),-24):(e<31?std::ldexp(float(m+1024),int(e)-25):INFINITY);return x&0x8000?-v:v;}
std::string asset_root(){const char* p=std::getenv("CUPHY_VORTEX_ASSET_DIR");return p?p:CUPHY_VORTEX_DEFAULT_ASSETS;}
size_t typesize(cuphyDataType_t t){switch(t){case CUPHY_R_32F:return 4;case CUPHY_C_32F:return 8;case CUPHY_R_16F:return 2;case CUPHY_C_16F:return 4;default:return 0;}}
}

// This opaque type is deliberately the type forward-declared by cuphy.h.
struct cuphyTensorDescriptor {cuphyDataType_t type=CUPHY_R_32F;std::vector<int> dim,stride;};
namespace {
bool shape(const cuphyTensorPrm_t* t,cuphyDataType_t type,std::initializer_list<int> v){
    if(!t||!t->desc||!t->pAddr||t->desc->type!=type||t->desc->dim!=std::vector<int>(v))return false;
    int s=1;for(size_t j=0;j<t->desc->dim.size();++j){if(t->desc->stride[j]!=s)return false;s*=t->desc->dim[j];}return true;}
std::vector<float> complex_table(const cuphyTensorPrm_t* t,int n){
    if(shape(t,CUPHY_C_32F,{n})||shape(t,CUPHY_C_32F,{n,1})){std::vector<float> v(2*n);std::memcpy(v.data(),t->pAddr,v.size()*4);return v;}
    require(shape(t,CUPHY_C_16F,{n})||shape(t,CUPHY_C_16F,{n,1}),CUPHY_STATUS_UNSUPPORTED_CONFIG);
    std::vector<float> v(2*n);for(int i=0;i<2*n;++i){uint16_t x;std::memcpy(&x,static_cast<const char*>(t->pAddr)+2*i,2);v[i]=f16(x);}return v;
}
}

struct cuphyPuschRx {
    Context ctx;
    std::array<Kernel,4> front;std::array<Kernel,5> sym;std::array<Kernel,4> dec;
    Buffer rx,dmrs,ls,h,noise,coef,pad,compact,raw,llr,lut,wfreq,shift,unshift,table,app,msg,hard,stat,tb,cbr,tbr,out,cf,tf;
    cuphyVortexPuschStats_t stats{};
    unsigned nt=0,slot=0,id=0,scid=0,cinit=0,maxiter=12;
    const void* input=nullptr;cuphyPuschDataOut_t* output=nullptr;
    bool phase1=false,ready=false,processed=false;
    unsigned static_maxiter=12;
    void init(const cuphyPuschStatPrms_t& s){
        ctx.open();uint64_t c,w,t;VX(vx_device_query(ctx.d,VX_CAPS_NUM_CORES,&c));VX(vx_device_query(ctx.d,VX_CAPS_NUM_WARPS,&w));VX(vx_device_query(ctx.d,VX_CAPS_NUM_THREADS,&t));
        nt=unsigned(std::min<uint64_t>(128,w*t));require(nt>=16&&(nt&(nt-1))==0,CUPHY_STATUS_ARCH_MISMATCH);
        stats.cores=c;stats.warps=w;stats.threads=t;stats.block_threads=nt;
        static_maxiter=s.fixedMaxNumLdpcItrs?s.fixedMaxNumLdpcItrs:12;
        require(static_maxiter<=12,CUPHY_STATUS_UNSUPPORTED_CONFIG);
        const auto r=asset_root();
        const unsigned fk[]={0,4,5,6};for(unsigned i=0;i<4;++i)front[i].load(ctx.d,r+"/front"+std::to_string(fk[i])+".vxbin");
        for(unsigned i=0;i<5;++i)sym[i].load(ctx.d,r+"/symbol"+std::to_string(i)+".vxbin");
        for(unsigned i=0;i<4;++i)dec[i].load(ctx.d,r+"/decode"+std::to_string(i)+".vxbin");
        auto b=[&](Buffer& x,size_t n){x.init(ctx.d,n);};
        b(rx,IQ_BYTES);b(dmrs,3*NP*8);b(ls,NP*8);b(h,F*8);b(noise,8);b(coef,F*12);b(pad,SYM*F*16);b(compact,RE*16);b(raw,LLR*4);b(llr,LLR*4);
        b(lut,GW*8);b(wfreq,3*24*25*4);b(shift,24*8);b(unshift,49*8);b(table,(47+2*316)*4);
        b(app,2*N*4);b(msg,2*316*Z*4);b(hard,2*N);b(stat,16);b(tb,A+24);b(cbr,8);b(tbr,4);b(out,TB_BYTES);b(cf,nt*4);b(tf,nt*4);
        lut.upload(ctx.q,file<uint32_t>(r+"/gold_lut.bin",GW*2));table.upload(ctx.q,file<uint32_t>(r+"/table.bin",47+2*316));
        require(shape(s.pWFreq4,CUPHY_R_32F,{25,24,3}),CUPHY_STATUS_UNSUPPORTED_CONFIG);
        wfreq.upload(ctx.q,s.pWFreq4->pAddr,3*24*25*4);
        shift.upload(ctx.q,complex_table(s.pShiftSeq4,24));unshift.upload(ctx.q,complex_table(s.pUnShiftSeq4,49));
        auto factors=[&](unsigned n,uint32_t poly){std::vector<uint32_t> v(nt);for(unsigned i=0;i<nt;++i){unsigned m=n-n*(i+1)/nt;uint32_t x=1;for(unsigned j=0;j<m;++j)x=((x<<1)&0xffffffu)^((x>>23)?poly:0u);v[i]=x;}return v;};
        cf.upload(ctx.q,factors(KP,0x800063u));tf.upload(ctx.q,factors(A+24,0x864cfbu));
    }
    template<class Args>uint64_t run(Kernel& k,const Args& a,unsigned n,unsigned local=0){auto s=count(ctx.d,stats.cores);k.run(ctx.q,a,n,nt,local);auto v=delta(s,count(ctx.d,stats.cores));stats.instructions+=v.i;stats.device_cycles+=v.c;return v.c;}
    void process(){
        require(ready);processed=false;
        auto c=stats.cores,w=stats.warps,t=stats.threads;stats={};stats.cores=c;stats.warps=w;stats.threads=t;stats.block_threads=nt;
        rx.upload(ctx.q,input,IQ_BYTES);
        auto blocks=[&](unsigned n){return (n+nt-1)/nt;};
        auto fa=[&](uint64_t a,uint64_t b,uint64_t c=0,uint64_t d=0,uint64_t e=0){return frontend_args_t{a,b,c,d,e,0,slot,id,scid,cinit};};
        stats.ch_est_cycles+=run(front[0],fa(lut.addr,dmrs.addr),blocks(57));
        stats.ch_est_cycles+=run(front[1],fa(rx.addr,dmrs.addr,ls.addr),blocks(NP));
        stats.ch_est_cycles+=run(front[2],fa(ls.addr,wfreq.addr,shift.addr,unshift.addr,h.addr),blocks(F));
        stats.noise_cycles=run(front[3],fa(rx.addr,dmrs.addr,h.addr,noise.addr),1,nt*4);
        std::array<symbol_args_t,5> sa={symbol_args_t{pad.addr,compact.addr,0,0,1,cinit},symbol_args_t{h.addr,coef.addr,noise.addr,0,1,cinit},symbol_args_t{rx.addr,coef.addr,pad.addr,compact.addr,1,cinit},symbol_args_t{compact.addr,raw.addr,0,0,1,cinit},symbol_args_t{raw.addr,llr.addr,lut.addr,0,1,cinit}};
        const unsigned sw[]={SYM*F*4,F,SYM*F,RE,GW};for(unsigned i=0;i<5;++i)stats.symbol_cycles+=run(sym[i],sa[i],blocks(sw[i]));
        // Fixed soft-input scaling into the FP32 normalized-min-sum adaptation.
        decode_args_t d{};d.z=Z;d.a=A;d.kprime=KP;d.e=E;d.qm=4;d.max_iter=maxiter;d.llr_scale=1.0f/128;
        auto da=[&](uint64_t a,uint64_t b,uint64_t c,uint64_t e=0,uint64_t f=0){auto x=d;x.p0=a;x.p1=b;x.p2=c;x.p3=e;x.p4=f;return x;};
        stats.rate_recovery_cycles=run(dec[0],da(llr.addr,app.addr,0),blocks(2*N));
        stats.ldpc_cycles=run(dec[1],da(app.addr,msg.addr,table.addr,hard.addr,stat.addr),2,nt*4);
        stats.crc_cycles+=run(dec[2],da(hard.addr,tb.addr,cbr.addr,cf.addr),2,nt*4);
        stats.crc_cycles+=run(dec[3],da(tb.addr,out.addr,tbr.addr,tf.addr),1,nt*4);
        processed=true;
    }
    void copy(){
        require(processed&&output);auto* o=output;
        out.download(ctx.q,o->pTbPayloads,TB_BYTES);cbr.download(ctx.q,o->pCbCrcs,8);tbr.download(ctx.q,o->pTbCrcs,4);
        auto v=stat.read<uint32_t>(ctx.q);auto n=noise.read<float>(ctx.q);
        for(unsigned i=0;i<2;++i){stats.iterations[i]=v[2*i];stats.syndrome[i]=v[2*i+1];}
        stats.noise_variance=n[0];if(o->pNoiseVarPreEq)o->pNoiseVarPreEq[0]=10*std::log10(std::max(n[0],1e-30f));
        // Static-channel specialization returns one channel estimate plane.
        if(o->pChannelEsts){h.download(ctx.q,o->pChannelEsts,F*8);o->pChannelEstSizes[0]=F;}
    }
};

// Transmitter shares precisely the same Context/Buffer/Kernel runtime
// abstractions as the receiver. User-facing data is a host-owned tensor.
struct cuphyPdschTx {
    Context ctx;
    std::array<Kernel,4> enc;Kernel scramble,dmrs_gen,mapper;
    Buffer payload,tb,cb,code,bits,scrambled,dmrs,grid16,grid32,lut,table,crcA,crcB,facA,facB;
    cuphyVortexPdschStats_t stats{};
    unsigned nt=0,slot=0,dmrs_id=0,scid=0,mask=0,start=0,n_sym=13,cinit=0;
    float beta_qam=1,beta_dmrs=1;
    bool ready=false,processed=false,half_output=false;
    const uint8_t* input=nullptr;void* output=nullptr;
    size_t memory=0;
    void init(){ctx.open();uint64_t c,w,t;VX(vx_device_query(ctx.d,VX_CAPS_NUM_CORES,&c));VX(vx_device_query(ctx.d,VX_CAPS_NUM_WARPS,&w));VX(vx_device_query(ctx.d,VX_CAPS_NUM_THREADS,&t));
        nt=unsigned(std::min<uint64_t>(128,w*t));require(nt>=16&&(nt&(nt-1))==0,CUPHY_STATUS_ARCH_MISMATCH);stats.cores=c;stats.warps=w;stats.threads=t;stats.block_threads=nt;
        auto r=asset_root();for(unsigned i=0;i<4;++i)enc[i].load(ctx.d,r+"/encode"+std::to_string(i)+".vxbin");scramble.load(ctx.d,r+"/front1.vxbin");dmrs_gen.load(ctx.d,r+"/pdsch0.vxbin");mapper.load(ctx.d,r+"/pdsch1.vxbin");
        auto b=[&](Buffer& x,size_t n){x.init(ctx.d,n);memory+=n;};b(payload,TB_BYTES);b(tb,1860);b(cb,2*968);b(code,2*N/8);b(bits,GW*4);b(scrambled,GW*4);b(dmrs,3*NP*8);b(grid16,IQ_BYTES);b(grid32,2*IQ_BYTES);
        b(lut,GW*8);b(table,(47+2*316)*4);b(crcA,256*4);b(crcB,256*4);b(facA,nt*4);b(facB,nt*4);
        lut.upload(ctx.q,file<uint32_t>(r+"/gold_lut.bin",GW*2));table.upload(ctx.q,file<uint32_t>(r+"/table.bin",47+2*316));
        auto advance=[](uint32_t x,unsigned n,uint32_t p){for(unsigned j=0;j<n;++j)x=((x<<1)&0xffffffu)^((x>>23)?p:0u);return x;};
        auto tab=[&](uint32_t p){std::vector<uint32_t> v(256);for(unsigned i=0;i<256;++i)v[i]=advance(i<<16,8,p);return v;};
        auto fac=[&](unsigned len,uint32_t p){std::vector<uint32_t> v(nt);for(unsigned i=0;i<nt;++i)v[i]=advance(1,8*(len-len*(i+1)/nt),p);return v;};
        crcA.upload(ctx.q,tab(0x864cfbu));crcB.upload(ctx.q,tab(0x800063u));facA.upload(ctx.q,fac(1857,0x864cfbu));facB.upload(ctx.q,fac(930,0x800063u));
    }
    template<class Args>uint64_t run(Kernel& k,const Args& a,unsigned n,unsigned local=0){auto x=count(ctx.d,stats.cores);k.run(ctx.q,a,n,nt,local);auto s=delta(x,count(ctx.d,stats.cores));stats.instructions+=s.i;stats.device_cycles+=s.c;return s.c;}
    void process(){require(ready);processed=false;auto c=stats.cores,w=stats.warps,t=stats.threads;stats={};stats.cores=c;stats.warps=w;stats.threads=t;stats.block_threads=nt;
        payload.upload(ctx.q,input,TB_BYTES);Buffer& grid=half_output?grid16:grid32;grid.upload(ctx.q,output,grid.size);
        auto blocks=[&](unsigned n){return (n+nt-1)/nt;};
        stats.tb_crc_cycles=run(enc[0],txenc_args_t{payload.addr,tb.addr,crcA.addr,facA.addr},1,nt*4);
        stats.cb_crc_cycles=run(enc[1],txenc_args_t{tb.addr,cb.addr,crcB.addr,facB.addr},2,nt*4);
        stats.ldpc_cycles=run(enc[2],txenc_args_t{cb.addr,code.addr,table.addr,0},2,68*11*4);
        stats.rate_match_cycles=run(enc[3],txenc_args_t{code.addr,bits.addr,0,0},blocks(GW));
        stats.scramble_cycles=run(scramble,frontend_args_t{bits.addr,lut.addr,scrambled.addr,0,0,0,slot,dmrs_id,scid,cinit},blocks(GW));
        auto da=[&](uint64_t a,uint64_t b,uint64_t cc){return pdsch_vortex_args_t{a,b,cc,slot,dmrs_id,scid,mask,start,n_sym,half_output?1u:0u,beta_qam,beta_dmrs};};
        stats.dmrs_cycles=run(dmrs_gen,da(lut.addr,dmrs.addr,0),blocks(57));
        stats.map_cycles=run(mapper,da(dmrs.addr,scrambled.addr,grid.addr),blocks(n_sym*F));grid.download(ctx.q,output,grid.size);processed=true;
    }
};

extern "C" {
cuphyStatus_t CUPHYWINAPI cuphyCreateTensorDescriptor(cuphyTensorDescriptor_t* p){return handle([&]{require(p);*p=new cuphyTensorDescriptor;});}
cuphyStatus_t CUPHYWINAPI cuphyDestroyTensorDescriptor(cuphyTensorDescriptor_t d){return handle([&]{require(d);delete d;});}
cuphyStatus_t CUPHYWINAPI cuphySetTensorDescriptor(cuphyTensorDescriptor_t d,cuphyDataType_t type,int n,const int dims[],const int strides[],unsigned flags){return handle([&]{
    require(d&&dims&&n>=1&&n<=5);require(typesize(type)>0,CUPHY_STATUS_UNSUPPORTED_TYPE);require(flags==0||flags==1,CUPHY_STATUS_UNSUPPORTED_CONFIG);
    std::vector<int> sh(n),st(n);int s=1;for(int i=0;i<n;++i){require(dims[i]>0&&s<=std::numeric_limits<int>::max()/dims[i]);sh[i]=dims[i];st[i]=(strides&&flags==0)?strides[i]:s;require(st[i]==s,CUPHY_STATUS_UNSUPPORTED_LAYOUT);s*=dims[i];}d->type=type;d->dim=std::move(sh);d->stride=std::move(st);
});}
cuphyStatus_t CUPHYWINAPI cuphyGetTensorDescriptor(cuphyTensorDescriptor_t d,int n,cuphyDataType_t* type,int* sz,int dims[],int strides[]){return handle([&]{require(d&&type&&sz&&n>=0&&!d->dim.empty());*type=d->type;*sz=d->dim.size();for(int i=0;i<std::min(n,*sz);++i){if(dims)dims[i]=d->dim[i];if(strides)strides[i]=d->stride[i];}});}
cuphyStatus_t CUPHYWINAPI cuphyGetTensorSizeInBytes(cuphyTensorDescriptor_t d,size_t* p){return handle([&]{require(d&&p&&!d->dim.empty());*p=typesize(d->type)*size_t(d->dim.back())*size_t(d->stride.back());});}
const char* CUPHYWINAPI cuphyGetErrorName(cuphyStatus_t s){switch(s){case CUPHY_STATUS_SUCCESS:return "CUPHY_STATUS_SUCCESS";case CUPHY_STATUS_INVALID_ARGUMENT:return "CUPHY_STATUS_INVALID_ARGUMENT";case CUPHY_STATUS_UNSUPPORTED_CONFIG:return "CUPHY_STATUS_UNSUPPORTED_CONFIG";case CUPHY_STATUS_NOT_SUPPORTED:return "CUPHY_STATUS_NOT_SUPPORTED";case CUPHY_STATUS_UNSUPPORTED_LAYOUT:return "CUPHY_STATUS_UNSUPPORTED_LAYOUT";case CUPHY_STATUS_UNSUPPORTED_TYPE:return "CUPHY_STATUS_UNSUPPORTED_TYPE";case CUPHY_STATUS_ARCH_MISMATCH:return "CUPHY_STATUS_ARCH_MISMATCH";case CUPHY_STATUS_ALLOC_FAILED:return "CUPHY_STATUS_ALLOC_FAILED";default:return "CUPHY_STATUS_INTERNAL_ERROR";}}
const char* CUPHYWINAPI cuphyGetErrorString(cuphyStatus_t s){return cuphyGetErrorName(s);}
cuphyStatus_t CUPHYWINAPI cuphyCreatePuschRx(cuphyPuschRxHndl_t* p,const cuphyPuschStatPrms_t* s,cudaStream_t stream){return handle([&]{
    require(p&&s);*p=nullptr;
    require(!stream&&s->nMaxCells==1&&s->nMaxCellsPerSlot==1&&s->pCellStatPrms,CUPHY_STATUS_UNSUPPORTED_CONFIG);
    const auto& cell=s->pCellStatPrms[0];require(cell.nRxAnt==1&&cell.nPrbUlBwp==106&&cell.mu==1,CUPHY_STATUS_UNSUPPORTED_CONFIG);
    require(!s->enableCfoCorrection&&!s->enableWeightedAverageCfo&&!s->enableToEstimation&&!s->enablePuschTdi&&!s->enableDftSOfdm&&!s->enableMassiveMIMO&&!s->enableEarlyHarq&&!s->enableDeviceGraphLaunch&&!s->enablePerPrgChEst&&!s->enableRssiMeasurement&&!s->enableSinrMeasurement&&!s->enableDebugEqOutput&&!s->ldpcUseHalf&&s->ldpcEarlyTermination&&!s->useCbLdpcDecoder&&!s->enableBatchedMemcpy&&!s->openRanFunctionalSplitOption&&!s->pWorkCancelInfo&&!s->workCancelMode&&s->chEstAlgo==PUSCH_CH_EST_ALGO_TYPE_LEGACY_MMSE&&s->eqCoeffAlgo==PUSCH_EQ_ALGO_TYPE_RZF,CUPHY_STATUS_UNSUPPORTED_CONFIG);
    require(!s->pOutInfo&&!s->pDbg&&!s->subSlotCompletedEvent&&!s->waitCompletedFullSlotEvent&&!s->waitCompletedSubSlotEvent&&!s->uciOnPuschCompletedEvent&&!s->pSymRxStatus,CUPHY_STATUS_NOT_SUPPORTED);
    auto h=std::make_unique<cuphyPuschRx>();h->init(*s);*p=h.release();
});}
cuphyStatus_t CUPHYWINAPI cuphySetupPuschRx(cuphyPuschRxHndl_t h,cuphyPuschDynPrms_t* d,cuphyPuschBatchPrmHndl_t batch){return handle([&]{
    require(h&&d);h->ready=false;h->processed=false;if(d->setupPhase==PUSCH_SETUP_PHASE_1)h->phase1=false;
    require(d->pCellGrpDynPrm&&d->pDataOut);require(!batch&&!d->phase1Stream&&!d->phase2Stream&&d->procModeBmsk==PUSCH_PROC_MODE_FULL_SLOT&&!d->pDataInOut&&!d->pDbg&&!d->pStatusOut,CUPHY_STATUS_NOT_SUPPORTED);
    auto* g=d->pCellGrpDynPrm;require(g->nCells==1&&g->nUeGrps==1&&g->nUes==1&&g->pCellPrms&&g->pUeGrpPrms&&g->pUePrms,CUPHY_STATUS_UNSUPPORTED_CONFIG);
    auto& u=g->pUePrms[0];auto& r=g->pUeGrpPrms[0];auto& c=g->pCellPrms[0];require(r.pDmrsDynPrm&&r.pCellPrm==&c&&u.pUeGrpPrm==&r&&r.pUePrmIdxs&&r.pUePrmIdxs[0]==0&&r.nUes==1&&c.cellPrmStatIdx==0&&c.cellPrmDynIdx==0&&u.ueGrpIdx==0);
    auto& dm=*r.pDmrsDynPrm;require(r.startPrb==0&&r.nPrb==50&&r.puschStartSym==0&&r.nPuschSym==13&&r.dmrsSymLocBmsk==DMRS_MASK&&!r.enablePerPrgChEstPerUeg&&dm.dmrsAddlnPos==2&&dm.dmrsMaxLen==1&&dm.nDmrsCdmGrpsNoData==1&&u.dmrsPortBmsk==1&&u.nUeLayers==1&&u.qamModOrder==4&&u.mcsIndex==14&&u.mcsTableIndex==0&&u.TBSize==TB_BYTES&&u.rv==0&&u.ndi==1&&!u.i_lbrm&&!u.enableTfPrcd&&!u.pUciPrms&&(u.pduBitmap&1)&&!(u.pduBitmap&~uint16_t(0x11)),CUPHY_STATUS_UNSUPPORTED_CONFIG);
    unsigned it=u.ldpcMaxNumItrPerUe?u.ldpcMaxNumItrPerUe:h->static_maxiter;require(it>=1&&it<=12,CUPHY_STATUS_UNSUPPORTED_CONFIG);
    auto* o=d->pDataOut;
    require(!o->pDataRx&&!o->pUciPayloads&&!o->pUciCrcFlags&&!o->pNumCsi2Bits&&!o->pTaEsts&&!o->pRssi&&!o->pRsrp&&!o->pNoiseVarPostEq&&!o->pSinrPreEq&&!o->pSinrPostEq&&!o->pCfoHz&&!o->nPerCellTbDests&&(!o->pChannelEsts||o->pChannelEstSizes),CUPHY_STATUS_NOT_SUPPORTED);
    o->totNumTbs=1;o->totNumCbs=2;o->totNumPayloadBytes=TB_BYTES;o->totNumUciSegs=0;o->isEarlyHarqPresent=0;o->isEarlySchCbDecodePresent=0;o->isFrontLoadedDmrsPresent=0;o->isEarlyHarqPresentCellMask=0;
    if(o->h_harqBufferSizeInBytes)o->h_harqBufferSizeInBytes[0]=0;
    if(o->pStartOffsetsCbCrc)o->pStartOffsetsCbCrc[0]=0;if(o->pStartOffsetsTbCrc)o->pStartOffsetsTbCrc[0]=0;if(o->pStartOffsetsTbPayload)o->pStartOffsetsTbPayload[0]=0;if(o->pChannelEstSizes)o->pChannelEstSizes[0]=F;
    if(d->setupPhase==PUSCH_SETUP_PHASE_1){h->phase1=true;h->ready=false;h->processed=false;return;}
    require(d->setupPhase==PUSCH_SETUP_PHASE_2&&h->phase1);require(d->pDataIn&&shape(d->pDataIn->pTDataRx,CUPHY_C_16F,{1272,14,1})&&!d->pDataIn->pTNoisePwr&&!d->pDataIn->pTX_72e&&!d->pDataIn->pTReeInv_72e&&o->pTbPayloads&&o->pTbCrcs&&o->pCbCrcs,CUPHY_STATUS_UNSUPPORTED_CONFIG);
    h->slot=c.slotNum;h->id=dm.dmrsScrmId;h->scid=u.scid;h->cinit=(uint32_t(u.rnti)<<15)+u.dataScramId;h->maxiter=it;h->input=d->pDataIn->pTDataRx->pAddr;h->output=o;h->ready=true;h->processed=false;
});}
cuphyStatus_t CUPHYWINAPI cuphyRunPuschRx(cuphyPuschRxHndl_t h,cuphyPuschRunPhase_t phase){return handle([&]{require(h);if(phase==PUSCH_RUN_FULL_SLOT_PROC)h->process();else if(phase==PUSCH_RUN_FULL_SLOT_COPY)h->copy();else if(phase==PUSCH_RUN_ALL_PHASES){h->process();h->copy();}else throw Failure{CUPHY_STATUS_NOT_SUPPORTED};});}
cuphyStatus_t CUPHYWINAPI cuphyDestroyPuschRx(cuphyPuschRxHndl_t h){return handle([&]{require(h);delete h;});}
cuphyStatus_t cuphyVortexGetPuschStats(cuphyPuschRxHndl_t h,cuphyVortexPuschStats_t* p){return handle([&]{require(h&&p&&h->processed);*p=h->stats;});}
cuphyStatus_t CUPHYWINAPI cuphyCreatePdschTx(cuphyPdschTxHndl_t* p,const cuphyPdschStatPrms_t* s){return handle([&]{
    require(p&&s);*p=nullptr;require(s->nCells==1&&s->pCellStatPrms&&!s->read_TB_CRC&&s->pipeline_processing_mode==PDSCH_FULL_PROCESSING&&!s->enableBatchedMemcpy&&!s->pOutInfo&&!s->pDbg,CUPHY_STATUS_UNSUPPORTED_CONFIG);
    auto& c=s->pCellStatPrms[0];require(c.nPrbDlBwp==106&&c.nTxAnt==1&&c.mu==1,CUPHY_STATUS_UNSUPPORTED_CONFIG);
    auto h=std::make_unique<cuphyPdschTx>();h->init();*p=h.release();
});}
cuphyStatus_t CUPHYWINAPI cuphySetupPdschTx(cuphyPdschTxHndl_t h,cuphyPdschDynPrms_t* d,cuphyPdschBatchPrmHndl_t batch){return handle([&]{
    require(h&&d);h->ready=false;h->processed=false;
    require(!batch&&!d->cuStream&&!(d->procModeBmsk&~uint64_t(6))&&!d->pTbCRCDataIn&&!d->pPostFecDataIn,CUPHY_STATUS_NOT_SUPPORTED);
    require(d->pCellGrpDynPrm&&d->pDataIn&&d->pDataOut);auto* g=d->pCellGrpDynPrm;
    require(g->nCells==1&&g->nUeGrps==1&&g->nUes==1&&g->nCws==1&&!g->nCsiRsPrms&&!g->nPrecodingMatrices&&g->pCellPrms&&g->pUeGrpPrms&&g->pUePrms&&g->pCwPrms,CUPHY_STATUS_UNSUPPORTED_CONFIG);
    auto& ce=g->pCellPrms[0];auto& ug=g->pUeGrpPrms[0];auto& u=g->pUePrms[0];auto& cw=g->pCwPrms[0];
    require(ug.pCellPrm==&ce&&u.pUeGrpPrm==&ug&&cw.pUePrm==&u&&ug.pDmrsDynPrm&&ug.pUePrmIdxs&&u.pCwIdxs&&ug.pUePrmIdxs[0]==0&&u.pCwIdxs[0]==0&&ug.nUes==1&&u.nCw==1);
    require(!ce.cellPrmStatIdx&&!ce.cellPrmDynIdx&&!ce.testModel&&!ce.nCsiRsPrms&&ug.startPrb==0&&ug.nPrb==50&&ug.resourceAlloc==1&&ug.pDmrsDynPrm->nDmrsCdmGrpsNoData==1&&u.nUeLayers==1&&u.dmrsPortBmsk==1&&!u.BWPStart&&!u.refPoint&&!u.enablePrcdBf&&!u.nlAbove16&&u.scid<=1&&u.dataScramId<=1023&&cw.mcsTableIndex==0&&cw.mcsIndex==14&&cw.targetCodeRate==5530&&cw.qamModOrder==4&&cw.rv==0&&cw.tbSize==TB_BYTES&&!cw.tbStartOffset&&!cw.n_PRB_LBRM,CUPHY_STATUS_UNSUPPORTED_CONFIG);
    require(std::isfinite(u.beta_qam)&&u.beta_qam>0&&u.beta_qam<=16&&std::isfinite(u.beta_dmrs)&&u.beta_dmrs>0&&u.beta_dmrs<=16,CUPHY_STATUS_VALUE_OUT_OF_RANGE);
    unsigned ns=ce.nPdschSym?ce.nPdschSym:ug.nPdschSym,start=ce.nPdschSym?ce.pdschStartSym:ug.pdschStartSym,mask=ce.dmrsSymLocBmsk?ce.dmrsSymLocBmsk:ug.dmrsSymLocBmsk;
    require(ns==13&&start+ns<=14&&__builtin_popcount(mask)==3&&!(mask&~(((1u<<ns)-1u)<<start)),CUPHY_STATUS_UNSUPPORTED_CONFIG);
    auto* in=d->pDataIn;auto* out=d->pDataOut->pTDataTx;require(in->pBufferType==cuphyPdschDataIn_t::CPU_BUFFER&&in->pTbInput&&in->pTbInput[0]&&out,CUPHY_STATUS_UNSUPPORTED_CONFIG);
    bool half=shape(out,CUPHY_C_16F,{1272,14,1});require(half||shape(out,CUPHY_C_32F,{1272,14,1}),CUPHY_STATUS_UNSUPPORTED_LAYOUT);
    h->slot=ce.slotNum;h->dmrs_id=u.dmrsScrmId;h->scid=u.scid;h->cinit=(uint32_t(u.rnti)<<15)+u.dataScramId;h->mask=mask;h->start=start;h->n_sym=ns;h->beta_qam=u.beta_qam;h->beta_dmrs=u.beta_dmrs;h->half_output=half;h->input=in->pTbInput[0];h->output=out->pAddr;h->ready=true;
    if(g->pCellMetrics){g->pCellMetrics[0].nTBs=1;g->pCellMetrics[0].tbSize=TB_BYTES;}
    if(d->pStatusInfo){d->pStatusInfo->status=CUPHY_PDSCH_STATUS_SUCCESS_OR_UNTRACKED_ISSUE;d->pStatusInfo->ueIdx=UINT16_MAX;d->pStatusInfo->cellPrmStatIdx=UINT16_MAX;}
});}
cuphyStatus_t CUPHYWINAPI cuphyRunPdschTx(cuphyPdschTxHndl_t h,uint64_t mode){return handle([&]{require(h);require(!(mode&~uint64_t(6)),CUPHY_STATUS_NOT_SUPPORTED);h->process();});}
cuphyStatus_t CUPHYWINAPI cuphyDestroyPdschTx(cuphyPdschTxHndl_t h){return handle([&]{require(h);delete h;});}
size_t cuphyGetGpuMemoryFootprintPdschTx(cuphyPdschTxHndl_t h){return h?h->memory:0;}
cuphyStatus_t cuphyVortexGetPdschStats(cuphyPdschTxHndl_t h,cuphyVortexPdschStats_t* p){return handle([&]{require(h&&p&&h->processed);*p=h->stats;});}
const char* cuphyVortexBackendName(void){return "Vortex native RISC-V SIMT, fixed PUSCH/PDSCH ABI subset (host tensors, synchronous)";}
}
