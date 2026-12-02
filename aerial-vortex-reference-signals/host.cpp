#include <vortex2.h>
#include <VX_types.h>
#include "args.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

constexpr unsigned NS=14, GOLD_WORDS=52, SRS_N=1632, SRS_GROUPS=136, SRS_BLOCKS=68, SRS_NSC=3276;
static void ck(vx_result_t r,const char* n){if(r!=VX_SUCCESS)throw std::runtime_error(std::string(n)+": "+vx_result_string(r));}
#define VX(x) ck((x),#x)
static void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
static void wait(vx_event_h e){auto x=vx_event_wait_value(e,1,VX_TIMEOUT_INFINITE);auto y=vx_event_release(e);VX(x);VX(y);}
struct Context {
    vx_device_h d=nullptr;vx_queue_h q=nullptr;
    ~Context(){if(q)vx_queue_release(q);if(d)vx_device_release(d);}
    void init(){VX(vx_device_open(0,&d));vx_queue_info_t a={sizeof(a),nullptr,VX_QUEUE_PRIORITY_NORMAL,0};VX(vx_queue_create(d,&a,&q));}
};
struct Buf {
    vx_buffer_h h=nullptr;uint64_t a=0;size_t n=0;
    Buf()=default;Buf(const Buf&)=delete;Buf& operator=(const Buf&)=delete;
    ~Buf(){if(h)vx_buffer_release(h);}
    void alloc(Context& c,size_t size){n=size;VX(vx_buffer_create(c.d,n,VX_MEM_READ|VX_MEM_WRITE,&h));VX(vx_buffer_address(h,&a));}
    void put(Context& c,const void* p){require(p!=nullptr,"null input");vx_event_h e;VX(vx_enqueue_write(c.q,h,0,p,n,0,nullptr,&e));wait(e);}
    void get(Context& c,void* p){require(p!=nullptr,"null output");vx_event_h e;VX(vx_enqueue_read(c.q,p,h,0,n,0,nullptr,&e));wait(e);}
    void zero(Context& c){std::vector<uint8_t> z(n);put(c,z.data());}
    void asset(Context& c,const std::string& name){std::ifstream f(name,std::ios::binary|std::ios::ate);require(f&&f.tellg()==std::streamoff(n),"bad asset size");std::vector<uint8_t> v(n);f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),n);require(bool(f),"bad asset read");put(c,v.data());}
};
struct Mod {
    vx_module_h m=nullptr;vx_kernel_h k=nullptr;
    ~Mod(){if(k)vx_kernel_release(k);if(m)vx_module_release(m);}
    void load(Context& c,const std::string& p){VX(vx_module_load_file(c.d,p.c_str(),&m));VX(vx_module_get_kernel(m,"main",&k));}
    void run(Context& c,const arg_t& a,unsigned blocks,unsigned nt){vx_launch_info_t l{};l.struct_size=sizeof(l);l.kernel=k;l.args_host=&a;l.args_size=sizeof(a);l.ndim=1;l.grid_dim[0]=blocks;l.block_dim[0]=nt;vx_event_h e;VX(vx_enqueue_launch(c.q,&l,0,nullptr,&e));wait(e);}
};
struct CsiMeta {uint32_t n,nsc,ports,rows_out,slot,identity;float beta;};
struct SrsMeta {uint32_t prime,root,symbol,comb_offset,nant;};
struct Stats {uint64_t cycles[10];uint32_t cores,warps,threads;};
struct Backend {
    Context c;std::array<Mod,10> mods;Buf lut,gold,wide_filter,narrow_filter;
    uint32_t cores=0,warps=0,threads=0,nt=0;
    void init(const std::string& path){
        c.init();uint64_t n,w,t;VX(vx_device_query(c.d,VX_CAPS_NUM_CORES,&n));VX(vx_device_query(c.d,VX_CAPS_NUM_WARPS,&w));VX(vx_device_query(c.d,VX_CAPS_NUM_THREADS,&t));
        cores=n;warps=w;threads=t;nt=std::min<uint64_t>(128,w*t);require(nt>=8&&!(nt&(nt-1)),"unsupported Vortex hardware");
        for(unsigned i=0;i<mods.size();++i)mods[i].load(c,path+"/stage"+std::to_string(i)+".vxbin");
        lut.alloc(c,2*GOLD_WORDS*4);lut.asset(c,path+"/gold_lut.bin");gold.alloc(c,NS*GOLD_WORDS*4);
        wide_filter.alloc(c,24*24*sizeof(IQ));wide_filter.asset(c,path+"/srs_wide.bin");
        narrow_filter.alloc(c,24*24*sizeof(IQ));narrow_filter.asset(c,path+"/srs_narrow.bin");
    }
    std::vector<uint64_t> counters(){std::vector<uint64_t> v(cores);for(unsigned i=0;i<cores;++i)VX(vx_device_mpm_query(c.d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MCYCLE,i,&v[i]));return v;}
    void launch(Stats& st,unsigned stage,arg_t a,unsigned n){require(n>0,"empty kernel launch");auto x=counters();mods[stage].run(c,a,(n+nt-1)/nt,nt);auto y=counters();uint64_t d=0;for(unsigned i=0;i<cores;++i){require(y[i]>=x[i],"device counter reset");d=std::max(d,y[i]-x[i]);}st.cycles[stage]+=d;}
    Stats stats(){Stats s{};s.cores=cores;s.warps=warps;s.threads=threads;return s;}
    static void validate(const CsiMeta& m,const PilotPlan* plans){
        require(plans&&m.n>0&&m.nsc<=3276&&m.nsc>=12&&m.nsc%12==0&&m.ports>=1&&m.ports<=32&&m.rows_out>=1&&m.rows_out<=819&&m.n==m.rows_out*m.ports,"invalid CSI dimensions");
        require(m.slot<320&&m.identity<=1023&&std::isfinite(m.beta)&&m.beta>0,"invalid CSI parameters");
        std::vector<uint8_t> used(size_t(m.ports)*NS*m.nsc,0),outputs(m.n,0);
        for(unsigned i=0;i<m.n;++i){auto& e=plans[i];require(e.port<m.ports&&e.out_rb<m.rows_out&&e.count>=1&&e.count<=8,"invalid CSI entry");require(!outputs[e.port*m.rows_out+e.out_rb]++,"duplicate CSI output");
            for(unsigned j=0;j<e.count;++j){auto& t=e.t[j];require(t.sc<m.nsc&&t.sym<NS&&t.m<832&&(t.sign==1||t.sign==-1),"invalid CSI RE");require(!used[(e.port*NS+t.sym)*m.nsc+t.sc]++,"overlapping CSI RE");}}
    }
    arg_t csi_args(const CsiMeta& m,unsigned nant){arg_t a{};a.n=m.n;a.nsc=m.nsc;a.nant=nant;a.ports=m.ports;a.rows_out=m.rows_out;a.slot=m.slot;a.identity=m.identity;a.beta=m.beta;return a;}
    void gen_gold(Stats& s,arg_t a){a.p[0]=lut.a;a.p[1]=gold.a;launch(s,0,a,NS*GOLD_WORDS);}
    Stats csi_tx(const CsiMeta& m,const PilotPlan* plans,IQ* io){
        validate(m,plans);Stats s=stats();Buf p,g;p.alloc(c,m.n*sizeof(PilotPlan));g.alloc(c,size_t(m.nsc)*NS*m.ports*sizeof(IQ));p.put(c,plans);g.put(c,io);
        auto a=csi_args(m,m.ports);gen_gold(s,a);a.p[0]=p.a;a.p[1]=gold.a;a.p[2]=g.a;launch(s,1,a,m.n);g.get(c,io);return s;
    }
    Stats csi_rx(const CsiMeta& m,const PilotPlan* plans,unsigned nant,const IQ* iq,IQ* est){
        validate(m,plans);require(nant>=1&&nant<=32,"invalid receive antennas");Stats s=stats();Buf p,g,h;
        p.alloc(c,m.n*sizeof(PilotPlan));g.alloc(c,size_t(m.nsc)*NS*nant*sizeof(IQ));h.alloc(c,size_t(m.n)*nant*sizeof(IQ));p.put(c,plans);g.put(c,iq);
        auto a=csi_args(m,nant);gen_gold(s,a);a.p[0]=p.a;a.p[1]=gold.a;a.p[2]=g.a;a.p[3]=h.a;launch(s,2,a,m.n*nant);h.get(c,est);return s;
    }
    static arg_t srs_args(const SrsMeta& m){
        require(m.prime>2&&m.prime<SRS_N&&m.root>0&&m.root<m.prime&&m.symbol<NS&&m.comb_offset<2&&m.nant>=1&&m.nant<=32,"invalid SRS parameters");
        arg_t a{};a.prime=m.prime;a.root=m.root;a.nsc=SRS_NSC;a.nant=m.nant;a.symbol=m.symbol;a.comb_offset=m.comb_offset;return a;
    }
    void gen_srs(Stats& s,arg_t a,Buf& seq){seq.alloc(c,SRS_N*sizeof(IQ));a.p[0]=seq.a;launch(s,3,a,(SRS_N+7)/8);}
    Stats srs_tx(const SrsMeta& m,IQ* grid){auto a=srs_args(m);Stats s=stats();Buf seq,g;g.alloc(c,SRS_NSC*NS*sizeof(IQ));g.zero(c);gen_srs(s,a,seq);a.p[0]=seq.a;a.p[1]=g.a;launch(s,4,a,SRS_N);g.get(c,grid);return s;}
    Stats srs_rx(const SrsMeta& m,const IQ* iq,IQ* est,IQ* metrics,IQ* corr_out){
        auto a=srs_args(m);Stats s=stats();Buf seq,g,ls,wide,corr,ramp,narrow,out,energy;
        g.alloc(c,size_t(SRS_NSC)*m.nant*sizeof(IQ));g.put(c,iq);ls.alloc(c,size_t(SRS_N)*m.nant*sizeof(IQ));wide.alloc(c,ls.n);narrow.alloc(c,ls.n);
        corr.alloc(c,SRS_BLOCKS*sizeof(IQ));ramp.alloc(c,SRS_N*sizeof(IQ));out.alloc(c,size_t(SRS_GROUPS)*m.nant*sizeof(IQ));energy.alloc(c,out.n);
        gen_srs(s,a,seq);a.p[0]=seq.a;a.p[1]=g.a;a.p[2]=ls.a;launch(s,5,a,SRS_N*m.nant);
        a.p[0]=ls.a;a.p[1]=wide_filter.a;a.p[2]=wide.a;launch(s,6,a,SRS_N*m.nant);
        a.p[0]=wide.a;a.p[1]=corr.a;a.p[2]=ramp.a;launch(s,7,a,SRS_BLOCKS);
        a.p[0]=ls.a;a.p[1]=narrow_filter.a;a.p[2]=ramp.a;a.p[3]=narrow.a;launch(s,8,a,SRS_N*m.nant);
        a.p[0]=ls.a;a.p[1]=narrow.a;a.p[2]=ramp.a;a.p[3]=out.a;a.p[4]=energy.a;launch(s,9,a,SRS_GROUPS*m.nant);
        out.get(c,est);energy.get(c,metrics);corr.get(c,corr_out);return s;
    }
};
template<class F> int checked(F f){try{f();return 0;}catch(const std::exception& e){std::fprintf(stderr,"reference signals Vortex: %s\n",e.what());return 1;}catch(...){return 1;}}
extern "C" {
int rs_create(const char* path,void** out){return checked([&]{require(path&&out,"null create");auto x=std::make_unique<Backend>();x->init(path);*out=x.release();});}
int rs_destroy(void* h){return checked([&]{delete static_cast<Backend*>(h);});}
int rs_csi_tx(void* h,const CsiMeta* m,const PilotPlan* p,IQ* io,Stats* s){return checked([&]{require(h&&m&&p&&io&&s,"null CSI TX parameter");*s=static_cast<Backend*>(h)->csi_tx(*m,p,io);});}
int rs_csi_rx(void* h,const CsiMeta* m,const PilotPlan* p,unsigned nr,const IQ* in,IQ* out,Stats* s){return checked([&]{require(h&&m&&p&&in&&out&&s,"null CSI RX parameter");*s=static_cast<Backend*>(h)->csi_rx(*m,p,nr,in,out);});}
int rs_srs_tx(void* h,const SrsMeta* m,IQ* grid,Stats* s){return checked([&]{require(h&&m&&grid&&s,"null SRS TX parameter");*s=static_cast<Backend*>(h)->srs_tx(*m,grid);});}
int rs_srs_rx(void* h,const SrsMeta* m,const IQ* in,IQ* out,IQ* energy,IQ* corr,Stats* s){return checked([&]{require(h&&m&&in&&out&&energy&&corr&&s,"null SRS RX parameter");*s=static_cast<Backend*>(h)->srs_rx(*m,in,out,energy,corr);});}
}
