#include <vortex2.h>
#include <VX_types.h>
#include "args.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using Bytes=std::vector<uint8_t>;
using Clock=std::chrono::steady_clock;
constexpr unsigned F=600,SYM=13,CARRIER=1272,RX_SYM=14,ALL_RE=F*SYM,VALID_RE=6900,LLR_COUNT=27600;
constexpr unsigned GW=(LLR_COUNT+31)/32,CINIT=(1234u<<15)+41;
constexpr size_t RX_SIZE=RX_SYM*CARRIER*4,H_SIZE=F*8,C_SIZE=F*12,PAD_SIZE=ALL_RE*16,COMPACT_SIZE=VALID_RE*16,LLR_SIZE=LLR_COUNT*4;
#define CHECK(expr) do {vx_result_t rc_=(expr);if(rc_!=VX_SUCCESS){std::fprintf(stderr,"%s: %s\n",#expr,vx_result_string(rc_));std::exit(2);}}while(0)

static double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
static Bytes read_bytes(const std::string& path,size_t size){
    std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f || f.tellg()!=static_cast<std::streamoff>(size)){
        std::fprintf(stderr,"Invalid input %s\n",path.c_str());std::exit(2);}
    Bytes b(size);f.seekg(0);f.read(reinterpret_cast<char*>(b.data()),b.size());if(!f)std::exit(2);return b;
}
template<class T> static T get(const Bytes& b,size_t i){T x;std::memcpy(&x,b.data()+sizeof(T)*i,sizeof(T));return x;}
static float half_value(uint16_t u){
    int e=(u>>10)&31;unsigned m=u&1023;
    float x=e==0?std::ldexp(float(m),-24):(e<31?std::ldexp(float(1024+m),e-25):INFINITY);
    return u&0x8000?-x:x;
}
struct Diff{size_t mismatches=0,nonfinite=0;double max_abs=0,max_rel=0;};
static Diff diff(const Bytes& a,const Bytes& b,bool half){
    if(a.size()!=b.size())std::exit(2);Diff d;size_t width=half?2:4;
    for(size_t i=0;i<a.size()/width;++i){
        float x=half?half_value(get<uint16_t>(a,i)):get<float>(a,i),y=half?half_value(get<uint16_t>(b,i)):get<float>(b,i);
        if(!std::isfinite(x)||!std::isfinite(y)){++d.nonfinite;continue;}
        if(x!=y)++d.mismatches;
        double err=std::abs(double(x)-double(y));d.max_abs=std::max(d.max_abs,err);
        d.max_rel=std::max(d.max_rel,err/std::max(1.0,std::abs(double(y))));
    }return d;
}
static size_t sign_check(const Bytes& a,const Bytes& sign){
    size_t errors=0,checked=0;
    for(size_t i=0;i<sign.size()/4;++i){float ref=get<float>(sign,i);if(ref==0)continue;++checked;
        uint16_t h=get<uint16_t>(a,i);float got=half_value(h);
        if(!std::isfinite(got)||((got>0)!=(ref>0)))++errors;
    }
    std::printf("SIGN_CHECK checked=%zu errors=%zu\n",checked,errors);return errors;
}
static size_t layout_check(const Bytes& padded,const Bytes& compact,unsigned batch){
    size_t errors=0;
    for(unsigned b=0;b<batch;++b){size_t out=b*VALID_RE*8;
        for(unsigned t=0;t<SYM;++t)for(unsigned f=0;f<F;++f){
            if((t==0||t==5||t==10)&&!(f&1))continue;
            size_t in=(b*ALL_RE+t*F+f)*8;
            for(unsigned k=0;k<8;++k)if(get<uint16_t>(padded,in+k)!=get<uint16_t>(compact,out+k))++errors;
            out+=8;
        }if(out!=(b+1)*VALID_RE*8)std::exit(2);
    }return errors;
}
static size_t pack_check(const Bytes& compact,const Bytes& raw,unsigned batch){
    size_t errors=0;
    for(size_t i=0;i<size_t(batch)*LLR_COUNT;++i)
        if(half_value(get<uint16_t>(compact,(i/4)*8+i%4))!=get<float>(raw,i))++errors;
    return errors;
}
static std::vector<uint8_t> gold_reference(){
    std::vector<uint8_t>x(LLR_COUNT+1631),y(x.size()),z(LLR_COUNT);x[0]=1;
    for(unsigned i=0;i<31;++i)y[i]=(CINIT>>i)&1;
    for(unsigned i=0;i<LLR_COUNT+1600;++i){x[i+31]=x[i+3]^x[i];y[i+31]=y[i+3]^y[i+2]^y[i+1]^y[i];}
    for(unsigned i=0;i<LLR_COUNT;++i)z[i]=x[i+1600]^y[i+1600];return z;
}
static size_t descramble_check(const Bytes& raw,const Bytes& final,unsigned batch){
    auto gold=gold_reference();size_t errors=0;
    for(size_t i=0;i<size_t(batch)*LLR_COUNT;++i){uint32_t expected=get<uint32_t>(raw,i)^(uint32_t(gold[i%LLR_COUNT])<<31);
        if(expected!=get<uint32_t>(final,i))++errors;}
    return errors;
}
struct Counter{uint64_t cycles=0,instrs=0;};
static std::vector<Counter> mpm(vx_device_h dev,unsigned cores){
    std::vector<Counter> c(cores);for(unsigned i=0;i<cores;++i){
        CHECK(vx_device_mpm_query(dev,VX_DCR_MPM_CLASS_BASE,VX_CSR_MCYCLE,i,&c[i].cycles));
        CHECK(vx_device_mpm_query(dev,VX_DCR_MPM_CLASS_BASE,VX_CSR_MINSTRET,i,&c[i].instrs));}
    return c;
}
static Counter delta(const std::vector<Counter>& a,const std::vector<Counter>& b){
    Counter c;for(unsigned i=0;i<a.size();++i){if(a[i].cycles<b[i].cycles||a[i].instrs<b[i].instrs)std::exit(2);
        c.cycles=std::max(c.cycles,a[i].cycles-b[i].cycles);c.instrs+=a[i].instrs-b[i].instrs;}
    return c;
}
static void wait_release(vx_event_h e){CHECK(vx_event_wait_value(e,1,VX_TIMEOUT_INFINITE));CHECK(vx_event_release(e));}
struct Buffer{
    vx_buffer_h h=nullptr;uint64_t addr=0;size_t n=0;
    void alloc(vx_device_h d,size_t size,uint32_t flags){n=size;CHECK(vx_buffer_create(d,n,flags,&h));CHECK(vx_buffer_address(h,&addr));}
    void upload(vx_queue_h q,const Bytes& b){if(b.size()!=n)std::exit(2);vx_event_h e=nullptr;CHECK(vx_enqueue_write(q,h,0,b.data(),n,0,nullptr,&e));wait_release(e);}
    Bytes download(vx_queue_h q){Bytes b(n);vx_event_h e=nullptr;CHECK(vx_enqueue_read(q,b.data(),h,0,n,0,nullptr,&e));wait_release(e);return b;}
    ~Buffer(){if(h)vx_buffer_release(h);}
};
struct Stage{
    const char* name=nullptr;vx_module_h m=nullptr;vx_kernel_h k=nullptr;vx_launch_info_t l{};
    void init(vx_device_h d,const char* n,const std::string& file,const symbol_args_t& a,unsigned work,unsigned nt){
        name=n;CHECK(vx_module_load_file(d,file.c_str(),&m));CHECK(vx_module_get_kernel(m,"main",&k));
        l.struct_size=sizeof(l);l.kernel=k;l.args_host=&a;l.args_size=sizeof(a);l.ndim=1;l.grid_dim[0]=(work+nt-1)/nt;l.block_dim[0]=nt;l.lmem_size=0;
    }
    vx_event_h launch(vx_queue_h q){vx_event_h e=nullptr;CHECK(vx_enqueue_launch(q,&l,0,nullptr,&e));return e;}
    ~Stage(){if(k)vx_kernel_release(k);if(m)vx_module_release(m);}
};

int main(int argc,char** argv){
    if(argc!=8){std::fprintf(stderr,"usage: host result_dir seed cores warps threads batch block_threads\n");return 2;}
    std::string root=argv[1],seed=argv[2];unsigned cores=std::stoul(argv[3]),warps=std::stoul(argv[4]),threads=std::stoul(argv[5]),batch=std::stoul(argv[6]),nt=std::stoul(argv[7]);
    if(!cores||!batch||!nt||nt>warps*threads||(seed=="negative"&&batch!=1))return 2;
    auto inputs=[&](const char* name,size_t n){Bytes b;b.reserve(n*batch);const char* seeds[]={"seed20261022","seed42","seed0"};
        for(unsigned j=0;j<batch;++j){auto a=read_bytes(root+"/"+(j?seeds[j%3]:seed)+"/"+name+".bin",n);b.insert(b.end(),a.begin(),a.end());}return b;};
    auto rx=inputs("rx",RX_SIZE),h=inputs("h",H_SIZE),coef_ref=inputs("coef_strict",C_SIZE),coef_math=inputs("coef",C_SIZE);
    auto padded_ref=inputs("padded_strict",PAD_SIZE),compact_ref=inputs("compact_strict",COMPACT_SIZE),padded_math=inputs("padded",PAD_SIZE);
    auto raw_ref=inputs("raw_strict",LLR_SIZE),final_ref=inputs("final_strict",LLR_SIZE),final_math=inputs("final",LLR_SIZE),sign=inputs("sign",ALL_RE*8*4);
    auto lut=read_bytes(root+"/gold_lut.bin",GW*8);
    vx_device_h dev=nullptr;vx_queue_h q=nullptr;CHECK(vx_device_open(0,&dev));
    uint64_t c=0,w=0,t=0;CHECK(vx_device_query(dev,VX_CAPS_NUM_CORES,&c));CHECK(vx_device_query(dev,VX_CAPS_NUM_WARPS,&w));CHECK(vx_device_query(dev,VX_CAPS_NUM_THREADS,&t));
    if(c!=cores||w!=warps||t!=threads){std::fprintf(stderr,"Unexpected device config %llu %llu %llu\n",(unsigned long long)c,(unsigned long long)w,(unsigned long long)t);return 2;}
    std::printf("CONFIG seed=%s rb=50 carrier_rb=106 symbols=13 qam=16 rx=1 layers=1 re=6900 llrs=27600 cores=%u warps=%u threads=%u block=%u batch=%u\n",seed.c_str(),cores,warps,threads,nt,batch);
    vx_queue_info_t qi={sizeof(qi),nullptr,VX_QUEUE_PRIORITY_NORMAL,0};CHECK(vx_queue_create(dev,&qi,&q));
    size_t errors=0;
    {
        Buffer drx,dh,dc,dp,dm,du,df,dlut;
        drx.alloc(dev,rx.size(),VX_MEM_READ);dh.alloc(dev,h.size(),VX_MEM_READ);dc.alloc(dev,coef_ref.size(),VX_MEM_READ|VX_MEM_WRITE);
        dp.alloc(dev,padded_ref.size(),VX_MEM_READ|VX_MEM_WRITE);dm.alloc(dev,compact_ref.size(),VX_MEM_READ|VX_MEM_WRITE);
        du.alloc(dev,raw_ref.size(),VX_MEM_READ|VX_MEM_WRITE);df.alloc(dev,final_ref.size(),VX_MEM_READ|VX_MEM_WRITE);dlut.alloc(dev,lut.size(),VX_MEM_READ);
        dlut.upload(q,lut);
        auto a0=Clock::now();drx.upload(q,rx);dh.upload(q,h);auto a1=Clock::now();
        std::printf("TRANSFER input bytes=%zu host_ms=%.3f\n",rx.size()+h.size(),ms(a0,a1));
        std::array<symbol_args_t,5> args={symbol_args_t{dp.addr,dm.addr,0,0,batch,CINIT},
            symbol_args_t{dh.addr,dc.addr,0,0,batch,CINIT},symbol_args_t{drx.addr,dc.addr,dp.addr,dm.addr,batch,CINIT},
            symbol_args_t{dm.addr,du.addr,0,0,batch,CINIT},symbol_args_t{du.addr,df.addr,dlut.addr,0,batch,CINIT}};
        const std::array<unsigned,5> work={batch*ALL_RE*4,batch*F,batch*ALL_RE,batch*VALID_RE,batch*GW};
        const std::array<const char*,5> names={"output_buffer_clear","equalizer_coefficients","equalize_llr_fused","llr_layout_and_fp32","gold_descramble"};
        std::array<Stage,5>s;
        for(unsigned i=0;i<s.size();++i)s[i].init(dev,names[i],root+"/stage"+std::to_string(i)+".vxbin",args[i],work[i],nt);
        // Make all intermediate results nonzero before the clear/computation.
        for(auto* buf:{&dc,&dp,&dm,&du,&df})buf->upload(q,Bytes(buf->n,0xa5));
        auto idle0=mpm(dev,cores),idle1=mpm(dev,cores);auto idle=delta(idle1,idle0);
        if(idle.cycles||idle.instrs){std::fprintf(stderr,"Idle counter advanced\n");return 2;}
        uint64_t cycles=0,instrs=0;Bytes padded,compact,raw;
        for(unsigned i=0;i<s.size();++i){
            auto c0=mpm(dev,cores);auto start=Clock::now();wait_release(s[i].launch(q));auto end=Clock::now();auto c1=mpm(dev,cores);auto d=delta(c1,c0);
            if(!d.cycles||!d.instrs)std::exit(2);cycles+=d.cycles;instrs+=d.instrs;
            std::printf("STAGE name=%s cycles=%llu instrs=%llu host_launch_sync_ms=%.3f\n",names[i],(unsigned long long)d.cycles,(unsigned long long)d.instrs,ms(start,end));
            if(i==0){auto p=dp.download(q),m=dm.download(q);auto bad=std::count_if(p.begin(),p.end(),[](auto x){return x!=0;})+std::count_if(m.begin(),m.end(),[](auto x){return x!=0;});errors+=bad;
                std::printf("CLEAR_CHECK byte_errors=%zu\n",size_t(bad));}
            else if(i==1){auto actual=dc.download(q);auto strict=diff(actual,coef_ref,false),math=diff(actual,coef_math,false);
                errors+=strict.mismatches+strict.nonfinite;
                std::printf("COEF_CHECK strict_mismatches=%zu nonfinite=%zu math_max_abs=%.9g math_max_relative=%.9g\n",strict.mismatches,strict.nonfinite,math.max_abs,math.max_rel);}
            else if(i==2){padded=dp.download(q);compact=dm.download(q);auto pv=diff(padded,padded_ref,true),cv=diff(compact,compact_ref,true),math=diff(padded,padded_math,true);
                auto le=layout_check(padded,compact,batch);auto se=sign_check(padded,sign);
                errors+=pv.mismatches+pv.nonfinite+cv.mismatches+cv.nonfinite+le+se;
                std::printf("SOFT_CHECK padded_mismatches=%zu compact_mismatches=%zu nonfinite=%zu layout_errors=%zu math_different=%zu math_max_abs=%.9g\n",pv.mismatches,cv.mismatches,pv.nonfinite+cv.nonfinite,le,math.mismatches,math.max_abs);}
            else if(i==3){raw=du.download(q);auto d=diff(raw,raw_ref,false);auto pe=pack_check(compact,raw,batch);errors+=d.mismatches+d.nonfinite+pe;
                std::printf("PACK_CHECK strict_mismatches=%zu nonfinite=%zu conversion_errors=%zu\n",d.mismatches,d.nonfinite,pe);}
            else {auto final=df.download(q);auto strict=diff(final,final_ref,false),math=diff(final,final_math,false);auto ge=descramble_check(raw,final,batch);
                errors+=strict.mismatches+strict.nonfinite+ge;
                std::printf("FINAL_CHECK strict_mismatches=%zu nonfinite=%zu gold_errors=%zu math_different=%zu math_max_abs=%.9g\n",strict.mismatches,strict.nonfinite,ge,math.mismatches,math.max_abs);}
        }
        std::printf("PROFILE_TOTAL cycles=%llu instrs=%llu\n",(unsigned long long)cycles,(unsigned long long)instrs);
        if(!errors){
            for(auto* b:{&dc,&dp,&dm,&du,&df})b->upload(q,Bytes(b->n,0xa5));
            auto c0=mpm(dev,cores);auto start=Clock::now();std::array<vx_event_h,5> ev{};
            for(unsigned i=0;i<s.size();++i)ev[i]=s[i].launch(q);
            CHECK(vx_event_wait_value(ev.back(),1,VX_TIMEOUT_INFINITE));auto end=Clock::now();auto c1=mpm(dev,cores);auto d=delta(c1,c0);
            for(auto e:ev)CHECK(vx_event_release(e));auto result=df.download(q);auto e=diff(result,final_ref,false);errors+=e.mismatches+e.nonfinite;
            std::printf("PIPELINE resident_max_core_cycles=%llu instrs=%llu host_wall_ms=%.3f final_mismatches=%zu\n",(unsigned long long)d.cycles,(unsigned long long)d.instrs,ms(start,end),e.mismatches);
            if(!errors){if(const char* path=std::getenv("VORTEX_SYMBOL_EXPORT_FINAL")){
                std::ofstream file(path,std::ios::binary);file.write(reinterpret_cast<const char*>(result.data()),result.size());
                if(!file){std::fprintf(stderr,"Unable to export device output\n");return 2;}
                std::printf("EXPORT final_device_llrs=%zu path=%s\n",result.size()/sizeof(float),path);
            }}}
    }
    CHECK(vx_queue_release(q));CHECK(vx_device_release(dev));
    std::printf("%s errors=%zu\n",errors?"FAILED!":"PASSED!",errors);return errors?1:0;
}
