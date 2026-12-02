#include <vortex2.h>
#include <VX_types.h>
#include "args.h"
#include <array>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "profile.h"
constexpr unsigned GW=(G+31)/32,C=CARRIER;
constexpr uint32_t MASK=(1u<<TBCRC)-1,POLY=TBCRC==16?0x1021u:0x864cfbu;
static void ck(vx_result_t r,const char* n){if(r!=VX_SUCCESS)throw std::runtime_error(std::string(n)+": "+vx_result_string(r));}
#define VX(x) ck((x),#x)
static void wait(vx_event_h e){auto x=vx_event_wait_value(e,1,VX_TIMEOUT_INFINITE);auto y=vx_event_release(e);VX(x);VX(y);}
struct Context{vx_device_h d=nullptr;vx_queue_h q=nullptr;~Context(){if(q)vx_queue_release(q);if(d)vx_device_release(d);}void init(){VX(vx_device_open(0,&d));vx_queue_info_t a={sizeof(a),nullptr,VX_QUEUE_PRIORITY_NORMAL,0};VX(vx_queue_create(d,&a,&q));}};
struct Buf{vx_buffer_h h=nullptr;uint64_t a=0;size_t bytes=0;~Buf(){if(h)vx_buffer_release(h);}void alloc(vx_device_h d,size_t n){bytes=n;VX(vx_buffer_create(d,n,VX_MEM_READ|VX_MEM_WRITE,&h));VX(vx_buffer_address(h,&a));}void put(vx_queue_h q,const void* p){vx_event_h e;VX(vx_enqueue_write(q,h,0,p,bytes,0,nullptr,&e));wait(e);}void get(vx_queue_h q,void* p){vx_event_h e;VX(vx_enqueue_read(q,p,h,0,bytes,0,nullptr,&e));wait(e);}};
struct Mod{vx_module_h m=nullptr;vx_kernel_h k=nullptr;~Mod(){if(k)vx_kernel_release(k);if(m)vx_module_release(m);}void load(vx_device_h d,const std::string& p){VX(vx_module_load_file(d,p.c_str(),&m));VX(vx_module_get_kernel(m,"main",&k));}void run(vx_queue_h q,const arg_t& a,unsigned blocks,unsigned nt,unsigned local){vx_launch_info_t l{};l.struct_size=sizeof(l);l.kernel=k;l.args_host=&a;l.args_size=sizeof(a);l.ndim=1;l.grid_dim[0]=blocks;l.block_dim[0]=nt;l.lmem_size=local;vx_event_h e;VX(vx_enqueue_launch(q,&l,0,nullptr,&e));wait(e);}};
static std::vector<uint8_t> read(const std::string& path,size_t n){std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f||f.tellg()!=std::streamoff(n))throw std::runtime_error("bad asset "+path);std::vector<uint8_t> v(n);f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),n);if(!f)throw std::runtime_error("read failed");return v;}
struct Config{uint32_t slot,rnti,data_id,dmrs_id,scid,max_iter,rv,ndi,bank;};
struct Stats{uint64_t cycles,groups[6];uint32_t iterations,syndrome;float noise[2];};
struct Radio{
    Context ctx;std::array<Mod,17>s;
    Buf payload,cb,code,parity,bits,dmrs,grid,iq,ls,h,noise,raw,llr,app,msg,hard,stat,out,crc,tab,lut,w,shift,unshift,crc_table;
    Buf harq[2],metric_partial,metric_out;bool harq_valid[2]={false,false};uint32_t harq_rnti[2]={},harq_data_id[2]={};bool want_measurement=false,have_measurement=false;uint64_t measurement_cycles=0;
    unsigned cores=0,nt=0,step=0;Config cfg{};Stats st{};bool busy=false;
    void init(const std::string& root){ctx.init();uint64_t c,b,t;VX(vx_device_query(ctx.d,VX_CAPS_NUM_CORES,&c));VX(vx_device_query(ctx.d,VX_CAPS_NUM_WARPS,&b));VX(vx_device_query(ctx.d,VX_CAPS_NUM_THREADS,&t));cores=c;nt=std::min<uint64_t>(b*t,128);if(nt<8||(nt&(nt-1)))throw std::runtime_error("unsupported Vortex config");
        for(unsigned i=0;i<s.size();++i)s[i].load(ctx.d,root+"/stage"+std::to_string(i)+".vxbin");auto alloc=[&](Buf& b,size_t n){b.alloc(ctx.d,n);};
        alloc(payload,A/8);alloc(cb,CB*KB*W*4);alloc(code,CB*N*W*4);alloc(parity,CB*4*W*4);alloc(bits,GW*4);alloc(dmrs,NP*8);alloc(grid,NS*C*8);alloc(iq,NR*NS*F*4);alloc(ls,NR*NP*8);alloc(h,NR*F*8);alloc(noise,NR*2*4);alloc(raw,G*4);alloc(llr,G*4);alloc(app,CB*N*Z*4);alloc(msg,CB*NNZ*Z*4);alloc(hard,CB*N*Z);alloc(stat,8*CB);alloc(out,A/8);alloc(crc,4);alloc(tab,(M+1+NNZ*2)*4);alloc(lut,GW*8);constexpr unsigned filter=FILTER_IN*6;alloc(w,3*filter*(filter+1)*4);alloc(shift,filter*8);alloc(unshift,(2*filter+1)*8);alloc(crc_table,256*4);
        auto asset=[&](Buf& b,const char* n){auto v=read(root+"/"+n,b.bytes);b.put(ctx.q,v.data());};asset(tab,"table.bin");asset(lut,"gold_lut.bin");asset(w,"wfreq.bin");asset(shift,"shift.bin");asset(unshift,"unshift.bin");
        for(auto& b:harq)alloc(b,CB*N*Z*4);
        want_measurement=std::getenv("VORTEX_ENABLE_MEASUREMENT")!=nullptr;alloc(metric_partial,(2*NR+1)*4);alloc(metric_out,(NR+10)*4);
        std::array<uint32_t,256> ct{};for(unsigned i=0;i<256;++i){uint32_t x=i<<(TBCRC-8);for(unsigned j=0;j<8;++j)x=((x<<1)&MASK)^((x>>(TBCRC-1))?POLY:0u);ct[i]=x;}crc_table.put(ctx.q,ct.data());
    }
    arg_t args(uint64_t a,uint64_t b=0,uint64_t c=0,uint64_t d=0,uint64_t e=0){return arg_t{{a,b,c,d,e,0},cfg.slot,cfg.rnti,cfg.data_id,cfg.dmrs_id,cfg.scid,cfg.max_iter,cfg.rv,cfg.ndi,cfg.bank};}
    unsigned blocks(unsigned work){return (work+nt-1)/nt;}
    std::vector<uint64_t> counters(){std::vector<uint64_t> v(cores);for(unsigned i=0;i<cores;++i)VX(vx_device_mpm_query(ctx.d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MCYCLE,i,&v[i]));return v;}
    uint64_t call(unsigned stage,const arg_t& a,unsigned n,unsigned local=0){bool trace=std::getenv("VORTEX_TRACE_STAGES")!=nullptr;if(trace)std::fprintf(stderr,"STAGE_BEGIN %u blocks=%u local=%u\n",stage,n,local);auto x=counters();s[stage].run(ctx.q,a,n,nt,local);auto y=counters();uint64_t v=0;for(unsigned i=0;i<cores;++i){if(y[i]<x[i])throw std::runtime_error("counter reset");v=std::max(v,y[i]-x[i]);}if(trace)std::fprintf(stderr,"STAGE_END %u cycles=%llu\n",stage,(unsigned long long)v);return v;}
    void validate(const Config& c){if(c.slot>=320||c.rnti<1||c.rnti>65535||c.data_id>1023||c.dmrs_id>65535||c.scid>1||c.max_iter<1||c.max_iter>12||c.rv>3||c.ndi>1||c.bank>1)throw std::runtime_error("invalid frame config");cfg=c;}
    uint64_t tx(const Config& c,const uint8_t* p,float* g){validate(c);payload.put(ctx.q,p);uint64_t cy=0;
        cy+=call(0,args(payload.a,cb.a,crc_table.a),CB,8);cy+=call(1,args(cb.a,code.a,tab.a),blocks(CB*N*W));cy+=call(13,args(code.a,parity.a),blocks(CB*4*W));cy+=call(14,args(code.a,parity.a,tab.a),blocks(CB*M*W));cy+=call(2,args(code.a,lut.a,bits.a),blocks(GW));cy+=call(3,args(lut.a,dmrs.a),blocks((NP+15)/16));cy+=call(4,args(dmrs.a,bits.a,grid.a),blocks(NS*C));grid.get(ctx.q,g);return cy;}
    void rxbegin(const Config& c,const uint16_t* p){validate(c);if(!c.ndi&&(!harq_valid[c.bank]||harq_rnti[c.bank]!=c.rnti||harq_data_id[c.bank]!=c.data_id))throw std::runtime_error("HARQ retransmission without matching initial TB");iq.put(ctx.q,p);st={};busy=true;step=0;measurement_cycles=0;have_measurement=false;}
    void rxstep(unsigned k){if(!busy||step!=k||k>=6)throw std::runtime_error("receive stage order");uint64_t v=0;
        if(k==0){v+=call(3,args(lut.a,dmrs.a),blocks((NP+15)/16));v+=call(5,args(iq.a,dmrs.a,ls.a),blocks(NR*NP));v+=call(6,args(ls.a,w.a,shift.a,unshift.a,h.a),blocks(NR*F));}
        if(k==1)v+=call(7,args(iq.a,dmrs.a,h.a,noise.a),NR,nt*4);
        if(k==2){v+=call(8,args(iq.a,h.a,noise.a,raw.a),blocks(RE));v+=call(9,args(raw.a,lut.a,llr.a),blocks(GW));if(want_measurement){measurement_cycles=call(15,args(iq.a,h.a,noise.a,metric_partial.a),2*NR+1,nt*4)+call(16,args(metric_partial.a,metric_out.a,noise.a),1);have_measurement=true;}}
        if(k==3){v+=call(10,args(llr.a,app.a,harq[cfg.bank].a),blocks(CB*N*Z));harq_valid[cfg.bank]=true;harq_rnti[cfg.bank]=cfg.rnti;harq_data_id[cfg.bank]=cfg.data_id;}
        if(k==4)v+=call(11,args(app.a,msg.a,tab.a,hard.a,stat.a),CB,nt*4);
        if(k==5)v+=call(12,args(hard.a,out.a,crc.a,crc_table.a),1,CB*4);
        st.groups[k]=v;st.cycles+=v;++step;
    }
    void finish(uint8_t* p,uint32_t* c,Stats* o){if(!busy||step!=6)throw std::runtime_error("receive not finished");out.get(ctx.q,p);crc.get(ctx.q,c);uint32_t z[2*CB];stat.get(ctx.q,z);float n[4];noise.get(ctx.q,n);for(unsigned b=0;b<CB;++b){st.iterations=std::max(st.iterations,z[2*b]);st.syndrome+=z[2*b+1];}st.noise[0]=n[0];st.noise[1]=n[1];*o=st;busy=false;}
};
template<class F0>int safe(F0 f){try{f();return 0;}catch(const std::exception& e){std::fprintf(stderr,"official Vortex: %s\n",e.what());return 1;}catch(...){return 1;}}
extern "C" {
int vf_create(const char* path,void** out){return safe([&]{auto x=std::make_unique<Radio>();x->init(path);*out=x.release();});}
int vf_destroy(void* p){return safe([&]{delete static_cast<Radio*>(p);});}
int vf_tx(void* p,const Config* c,const uint8_t* in,float* out,uint64_t* cy){return safe([&]{*cy=static_cast<Radio*>(p)->tx(*c,in,out);});}
int vf_tx_code(void* p,uint32_t* out){return safe([&]{auto r=static_cast<Radio*>(p);r->code.get(r->ctx.q,out);});}
int vf_tx_bits(void* p,uint32_t* out){return safe([&]{auto r=static_cast<Radio*>(p);r->bits.get(r->ctx.q,out);});}
int vf_rx_soft(void* p,unsigned bank,float* out){return safe([&]{auto r=static_cast<Radio*>(p);if(bank>1||!r->harq_valid[bank])throw std::runtime_error("invalid HARQ bank");r->harq[bank].get(r->ctx.q,out);});}
int vf_rx_llr(void* p,float* out){return safe([&]{auto r=static_cast<Radio*>(p);r->llr.get(r->ctx.q,out);});}
int vf_rx_measurements(void* p,float* out,uint64_t* cycles){return safe([&]{auto r=static_cast<Radio*>(p);if(!r->have_measurement)throw std::runtime_error("measurement not available");r->metric_out.get(r->ctx.q,out);*cycles=r->measurement_cycles;});}
int vf_rx_measurement_inputs(void* p,float* h,float* noise){return safe([&]{auto r=static_cast<Radio*>(p);if(!r->have_measurement)throw std::runtime_error("measurement not available");r->h.get(r->ctx.q,h);r->noise.get(r->ctx.q,noise);});}
int vf_rx_begin(void* p,const Config* c,const uint16_t* in){return safe([&]{static_cast<Radio*>(p)->rxbegin(*c,in);});}
int vf_rx_step(void* p,unsigned i){return safe([&]{static_cast<Radio*>(p)->rxstep(i);});}
int vf_rx_finish(void* p,uint8_t* out,uint32_t* crc,Stats* st){return safe([&]{static_cast<Radio*>(p)->finish(out,crc,st);});}
int vf_rx_run(void* p,const Config* c,const uint16_t* in,uint8_t* out,uint32_t* crc,Stats* st){return safe([&]{auto r=static_cast<Radio*>(p);r->rxbegin(*c,in);for(unsigned i=0;i<6;++i)r->rxstep(i);r->finish(out,crc,st);});}
}
