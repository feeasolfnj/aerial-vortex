#include <vortex2.h>
#include <VX_types.h>
#include "full_args.h"
#include "../native_args.h"

#include <array>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using Clock=std::chrono::steady_clock;
using Bytes=std::vector<uint8_t>;
#define CHECK(expr) do { vx_result_t check_rc_=(expr); if (check_rc_!=VX_SUCCESS) { \
    std::fprintf(stderr,"Vortex %s: %s\n",#expr,vx_result_string(check_rc_)); std::exit(2); } } while(0)

static double ms(Clock::time_point a,Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
static Bytes read_bytes(const std::string& path,size_t expected) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f || f.tellg()!=static_cast<std::streamoff>(expected)) {
        std::fprintf(stderr,"Bad reference: %s\n",path.c_str()); std::exit(2);
    }
    Bytes b(expected); f.seekg(0); f.read(reinterpret_cast<char*>(b.data()),b.size());
    if(!f) std::exit(2);
    return b;
}
static unsigned mismatch(const Bytes& a,const Bytes& b) {
    if(a.size()!=b.size()) std::exit(2);
    unsigned n=0;
    for(size_t i=0;i<a.size();++i) n+=__builtin_popcount(unsigned(a[i]^b[i]));
    return n;
}
static unsigned bit(const Bytes& b,size_t idx) {return (b[idx/8]>>(idx%8))&1u;}
static unsigned rate_mismatch(const Bytes& actual,const Bytes& expected,unsigned batch) {
    unsigned n=0; constexpr unsigned E=7200;
    for(unsigned cb=0;cb<2*batch;++cb) for(unsigned i=0;i<E;++i) {
        unsigned pos=2*(i%(E/2))+i/(E/2);
        n+=bit(actual,cb*E+pos)!=bit(expected,cb*E+i);
    }
    return n;
}

struct Counter {uint64_t cycles,instrs;};
static std::vector<Counter> mpm(vx_device_h d,unsigned cores) {
    std::vector<Counter> x(cores);
    for(unsigned i=0;i<cores;++i) {
        CHECK(vx_device_mpm_query(d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MCYCLE,i,&x[i].cycles));
        CHECK(vx_device_mpm_query(d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MINSTRET,i,&x[i].instrs));
    }
    return x;
}
static Counter subtract(const std::vector<Counter>& a,const std::vector<Counter>& b) {
    if(a.size()!=b.size()) std::exit(2);
    Counter d{};
    for(size_t i=0;i<a.size();++i) {
        if(a[i].cycles<b[i].cycles || a[i].instrs<b[i].instrs) {
            std::fprintf(stderr,"Unexpected counter reset\n"); std::exit(2);
        }
        // Vortex's official perf report uses maximum core cycles and sum
        // of instructions. Do this on deltas rather than sum elapsed cycles.
        d.cycles=std::max(d.cycles,a[i].cycles-b[i].cycles);
        d.instrs+=a[i].instrs-b[i].instrs;
    }
    return d;
}

// Optional raw MPM snapshots for the completed stage, following the official
// runtime's core- versus socket-scoped counter aggregation. The regular
// benchmark remains unchanged when AERIAL_FULL_PROFILE is not set.
struct ProfileField {const char* name; uint32_t cls,csr; bool socket;};
static constexpr ProfileField profile_fields[]={
    {"core_cycles",VX_DCR_MPM_CLASS_BASE,VX_CSR_MCYCLE,false},
    {"sched_idle",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_SCHED_IDLE,false},
    {"active_warps",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_ACTIVE_WARPS,false},
    {"issued_warps",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_ISSUED_WARPS,false},
    {"issued_threads",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_ISSUED_THREADS,false},
    {"stall_scrb",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_STALL_SCRB,false},
    {"stall_alu",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_STALL_ALU,false},
    {"stall_lsu",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_STALL_LSU,false},
    {"stall_fetch",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_STALL_FETCH,false},
    {"stall_ibuf",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_STALL_IBUF,false},
    {"stall_opds",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_STALL_OPDS,false},
    {"branches",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_BRANCHES,false},
    {"divergence",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_DIVERGENCE,false},
    {"loads",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_LOADS,false},
    {"load_lt",VX_DCR_MPM_CLASS_CORE,VX_CSR_MPM_LOAD_LT,false},
    {"icache_reads",VX_DCR_MPM_CLASS_ICACHE,VX_CSR_MPM_ICACHE_READS,true},
    {"icache_miss",VX_DCR_MPM_CLASS_ICACHE,VX_CSR_MPM_ICACHE_MISS_R,true},
    {"dcache_reads",VX_DCR_MPM_CLASS_DCACHE,VX_CSR_MPM_DCACHE_READS,true},
    {"dcache_writes",VX_DCR_MPM_CLASS_DCACHE,VX_CSR_MPM_DCACHE_WRITES,true},
    {"dcache_miss_r",VX_DCR_MPM_CLASS_DCACHE,VX_CSR_MPM_DCACHE_MISS_R,true},
    {"dcache_miss_w",VX_DCR_MPM_CLASS_DCACHE,VX_CSR_MPM_DCACHE_MISS_W,true},
    {"dcache_bank_st",VX_DCR_MPM_CLASS_DCACHE,VX_CSR_MPM_DCACHE_BANK_ST,true},
    {"lmem_reads",VX_DCR_MPM_CLASS_MEM,VX_CSR_MPM_LMEM_READS,false},
    {"lmem_writes",VX_DCR_MPM_CLASS_MEM,VX_CSR_MPM_LMEM_WRITES,false},
    {"lmem_bank_st",VX_DCR_MPM_CLASS_MEM,VX_CSR_MPM_LMEM_BANK_ST,false},
};
using Profile=std::array<uint64_t,sizeof(profile_fields)/sizeof(profile_fields[0])>;
static Profile profile(vx_device_h d,unsigned cores,unsigned socket) {
    Profile p{};
    for(size_t i=0;i<p.size();++i) {
        auto f=profile_fields[i];
        for(unsigned c=0;c<cores;c+=f.socket?socket:1) {
            uint64_t x=0; CHECK(vx_device_mpm_query(d,f.cls,f.csr,c,&x)); p[i]+=x;
        }
    }
    return p;
}
static void print_profile(const char* name,const Profile& a,const Profile& b) {
    std::printf("DETAIL name=%s",name);
    for(size_t i=0;i<a.size();++i) {
        // SimX resets cache/local-memory and operand collector statistics at
        // each launch (ProcessorImpl::reset); core MPM fields are free-running.
        // This diagnostic is deliberately restricted to this SimX semantics.
        const auto& f=profile_fields[i];
        bool per_launch=f.cls==VX_DCR_MPM_CLASS_ICACHE || f.cls==VX_DCR_MPM_CLASS_DCACHE ||
                        f.cls==VX_DCR_MPM_CLASS_MEM || f.csr==VX_CSR_MPM_STALL_OPDS;
        // Bank collision counters are derived from the crossbars and survive
        // the per-launch reset even when the cache/local-memory totals reset.
        if((f.cls==VX_DCR_MPM_CLASS_DCACHE && f.csr==VX_CSR_MPM_DCACHE_BANK_ST) ||
           (f.cls==VX_DCR_MPM_CLASS_MEM && f.csr==VX_CSR_MPM_LMEM_BANK_ST)) per_launch=false;
        if(!per_launch && b[i]<a[i]) {std::fprintf(stderr,"Unexpected MPM reset: %s\n",f.name);std::exit(2);}
        std::printf(" %s=%llu",f.name,(unsigned long long)(per_launch?b[i]:b[i]-a[i]));
    }
    std::puts("");
}
static void wait_release(vx_event_h e) {
    CHECK(vx_event_wait_value(e,1,VX_TIMEOUT_INFINITE)); CHECK(vx_event_release(e));
}

struct DeviceBuffer {
    vx_buffer_h h=nullptr; size_t size=0; uint64_t addr=0;
    void alloc(vx_device_h dev,size_t n,uint32_t flags) {
        size=n; CHECK(vx_buffer_create(dev,n,flags,&h)); CHECK(vx_buffer_address(h,&addr));
    }
    ~DeviceBuffer(){if(h) vx_buffer_release(h);}
    void upload(vx_queue_h q,const Bytes& b)const {
        if(b.size()!=size) std::exit(2);
        vx_event_h e=nullptr;
        CHECK(vx_enqueue_write(q,h,0,b.data(),b.size(),0,nullptr,&e)); wait_release(e);
    }
    Bytes download(vx_queue_h q)const {
        Bytes b(size); vx_event_h e=nullptr;
        CHECK(vx_enqueue_read(q,b.data(),h,0,size,0,nullptr,&e)); wait_release(e); return b;
    }
};

struct Stage {
    const char* name=nullptr; vx_module_h module=nullptr; vx_kernel_h kernel=nullptr;
    vx_launch_info_t desc{}; const DeviceBuffer* output=nullptr; const Bytes* reference=nullptr;
    ~Stage(){if(kernel) vx_kernel_release(kernel); if(module) vx_module_release(module);}
    void init(vx_device_h dev,const char* n,const std::string& file,const void* args,size_t argsize,
              uint32_t blocks,uint32_t nt,uint32_t lmem,const DeviceBuffer& dst,const Bytes& ref) {
        name=n; output=&dst; reference=&ref;
        CHECK(vx_module_load_file(dev,file.c_str(),&module)); CHECK(vx_module_get_kernel(module,"main",&kernel));
        desc.struct_size=sizeof(desc); desc.kernel=kernel; desc.args_host=args; desc.args_size=argsize;
        desc.ndim=1; desc.grid_dim[0]=blocks; desc.block_dim[0]=nt;desc.lmem_size=lmem;
    }
    vx_event_h enqueue(vx_queue_h q) const {
        vx_event_h e=nullptr; CHECK(vx_enqueue_launch(q,&desc,0,nullptr,&e));return e;
    }
};

static const char* names[]={"input_format_prepare","tb_crc24a","segmentation_cb_crc24b","ldpc_encode","rate_match_interleave_pack"};

int main(int argc,char** argv) {
    if(argc!=4 && argc!=9 && argc!=10) {std::fprintf(stderr,"usage: full_host result_dir seed_dir bitwise|packed [cores warps threads batch block_threads [kernel_dir]]\n"); return 2;}
    std::string root=argv[1], seed=argv[2], dir=root+"/"+seed;
    std::string variant=argv[3];
    if(variant!="packed" && variant!="bitwise") return 2;
    bool sweep=argc>=9;
    unsigned want_cores=sweep?std::stoul(argv[4]):1,want_warps=sweep?std::stoul(argv[5]):4,
             want_threads=sweep?std::stoul(argv[6]):4,batch=sweep?std::stoul(argv[7]):1,
             nt=sweep?std::stoul(argv[8]):16;
    if(!want_cores || !want_warps || !want_threads || !batch || nt>want_warps*want_threads ||
       (nt!=16 && nt!=32 && nt!=64 && nt!=128 && nt!=256) || (seed=="negative" && batch!=1)) return 2;
    std::string kernel_dir=argc==10?argv[9]:root;
    constexpr size_t TB=1188,CB=1232,LDPC=3696,OUT=1800;
    const std::array<std::string,3> seeds={"seed20261022","seed42","seed0"};
    auto inputs_for=[&](const char* name,size_t bytes) {
        Bytes result;result.reserve(bytes*batch);
        for(unsigned i=0;i<batch;++i) {
            std::string selected=(i==0||seed=="negative")?seed:seeds[i%seeds.size()];
            auto b=read_bytes(root+"/"+selected+"/"+name,bytes);
            result.insert(result.end(),b.begin(),b.end());
        }
        return result;
    };
    auto raw=inputs_for("raw.bin",TB);
    std::array<Bytes,5> refs={inputs_for("prepared.bin",TB),inputs_for("tb.bin",TB),
        inputs_for("cb.bin",CB),inputs_for("ldpc.bin",LDPC),inputs_for("final.bin",OUT)};
    auto rate=inputs_for("rate.bin",OUT);
    std::string suffix=nt==16?"":"_"+std::to_string(nt);
    auto crc_table=read_bytes(root+"/crc_tables"+suffix+".bin",(512+2*nt)*4);
    auto ldpc_table=read_bytes((std::string(std::getenv("HOME")) + "/vortex-aerial-ldpc-20261125/table.bin"),(47+2*316)*4);

    vx_device_h dev=nullptr; vx_queue_h q=nullptr; CHECK(vx_device_open(0,&dev));
    uint64_t cores=0,warps=0,threads=0;
    CHECK(vx_device_query(dev,VX_CAPS_NUM_CORES,&cores)); CHECK(vx_device_query(dev,VX_CAPS_NUM_WARPS,&warps));
    CHECK(vx_device_query(dev,VX_CAPS_NUM_THREADS,&threads));
    if(cores!=want_cores || warps!=want_warps || threads!=want_threads) {
        std::fprintf(stderr,"Unexpected simulator configuration: %llu,%llu,%llu\n",
            (unsigned long long)cores,(unsigned long long)warps,(unsigned long long)threads);return 2;
    }
    std::printf("CONFIG seed=%s variant=%s BG=1 Zc=224 A=9480 C=2 K=4928 F=152 G=14400 Qm=2 RV=0 cores=%u warps=%u threads=%u batch=%u block_threads=%u\n",seed.c_str(),variant.c_str(),want_cores,want_warps,want_threads,batch,nt);
    const bool collect_profile=std::getenv("AERIAL_FULL_PROFILE")!=nullptr;
    uint64_t socket=1,issue_width=1;
    if(collect_profile) {
        const char* driver=std::getenv("VORTEX_DRIVER");
        if(!driver || std::string(driver)!="simx") {
            std::fprintf(stderr,"AERIAL_FULL_PROFILE currently supports the verified SimX counter semantics only.\n");return 2;
        }
        CHECK(vx_device_query(dev,VX_CAPS_SOCKET_SIZE,&socket));
        CHECK(vx_device_query(dev,VX_CAPS_ISSUE_WIDTH,&issue_width));
        if(!socket || !issue_width) return 2;
        std::printf("DETAIL_CONFIG cores=%llu warps=%llu threads=%llu socket=%llu issue_width=%llu\n",
            (unsigned long long)cores,(unsigned long long)warps,(unsigned long long)threads,
            (unsigned long long)socket,(unsigned long long)issue_width);
    }
    vx_queue_info_t qi={sizeof(qi),nullptr,VX_QUEUE_PRIORITY_NORMAL,0}; CHECK(vx_queue_create(dev,&qi,&q));
    unsigned mismatches=0;
    {
        DeviceBuffer input,prepared,tb,cb,ldpc,out,ctab,ltab;
        input.alloc(dev,TB*batch,VX_MEM_READ); prepared.alloc(dev,TB*batch,VX_MEM_READ|VX_MEM_WRITE);
        tb.alloc(dev,TB*batch,VX_MEM_READ|VX_MEM_WRITE); cb.alloc(dev,CB*batch,VX_MEM_READ|VX_MEM_WRITE);
        ldpc.alloc(dev,LDPC*batch,VX_MEM_READ|VX_MEM_WRITE); out.alloc(dev,OUT*batch,VX_MEM_READ|VX_MEM_WRITE);
        ctab.alloc(dev,crc_table.size(),VX_MEM_READ); ltab.alloc(dev,ldpc_table.size(),VX_MEM_READ);
        ctab.upload(q,crc_table); ltab.upload(q,ldpc_table);
        full_args_t f0{input.addr,prepared.addr,0},f1{prepared.addr,tb.addr,ctab.addr},
                    f2{tb.addr,cb.addr,ctab.addr},f4{ldpc.addr,out.addr,0};
        native_args_t f3{cb.addr,ldpc.addr,ltab.addr,1,0};
        std::array<Stage,5> s;
        s[0].init(dev,names[0],kernel_dir+"/stage1r.vxbin",&f0,sizeof(f0),batch,nt,0,prepared,refs[0]);
        s[1].init(dev,names[1],kernel_dir+"/stage2r.vxbin",&f1,sizeof(f1),batch,nt,nt*4,tb,refs[1]);
        s[2].init(dev,names[2],kernel_dir+"/stage3r.vxbin",&f2,sizeof(f2),2*batch,nt,nt*4,cb,refs[2]);
        s[3].init(dev,names[3],(std::string(std::getenv("HOME")) + "/vortex-aerial-ldpc-20261125/native.vxbin"),&f3,sizeof(f3),2*batch,nt,1904,ldpc,refs[3]);
        s[4].init(dev,names[4],kernel_dir+(variant=="packed"?"/stage5r.vxbin":"/stage4r.vxbin"),&f4,sizeof(f4),2*batch,nt,0,out,refs[4]);

        // Counters are free-running between launches; subtract snapshots.
        auto idle0=mpm(dev,want_cores),idle1=mpm(dev,want_cores);
        auto idle=subtract(idle1,idle0);
        std::printf("IDLE_COUNTER_DELTA cycles=%llu instrs=%llu\n",(unsigned long long)idle.cycles,(unsigned long long)idle.instrs);
        auto start=Clock::now(); input.upload(q,raw);auto end=Clock::now();
        std::printf("TRANSFER stage=input_upload bytes=%zu host_ms=%.3f\n",raw.size(),ms(start,end));
        uint64_t total_cycles=0,total_instrs=0;
        for(auto& stage:s) {
            Profile p0{},p1{};
            if(collect_profile) p0=profile(dev,want_cores,socket);
            auto c0=mpm(dev,want_cores); start=Clock::now(); wait_release(stage.enqueue(q));end=Clock::now();auto c1=mpm(dev,want_cores);
            if(collect_profile) {p1=profile(dev,want_cores,socket);print_profile(stage.name,p0,p1);}
            Counter delta=subtract(c1,c0);
            if(!delta.instrs || !delta.cycles) std::exit(2);
            total_cycles+=delta.cycles;total_instrs+=delta.instrs;
            auto actual=stage.output->download(q);
            unsigned bad=mismatch(actual,*stage.reference); mismatches+=bad;
            std::printf("STAGE name=%s cycles=%llu instrs=%llu host_launch_sync_ms=%.3f bit_errors=%u compared_bits=%zu\n",
                stage.name,(unsigned long long)delta.cycles,(unsigned long long)delta.instrs,ms(start,end),bad,actual.size()*8);
            if(&stage==&s.back()) {
                auto err=rate_mismatch(actual,rate,batch);mismatches+=err;
                std::printf("VERIFY rate_selection_bit_errors=%u final_bit_errors=%u\n",err,bad);
            }
        }
        std::printf("PROFILE_TOTAL cycles=%llu instrs=%llu\n",(unsigned long long)total_cycles,(unsigned long long)total_instrs);
        start=Clock::now(); auto final=out.download(q); end=Clock::now();
        std::printf("TRANSFER stage=output_download bytes=%zu host_ms=%.3f\n",final.size(),ms(start,end));
        if(mismatches) {
            std::printf("FAILED! total_bit_errors=%u\n",mismatches);
        } else {
            auto run_pipeline=[&](bool host_io) {
                // Clear all outputs outside timing; no stale results can pass.
                for(auto* b:{&prepared,&tb,&cb,&ldpc,&out}) b->upload(q,Bytes(b->size,0xa5));
                auto before=mpm(dev,want_cores);auto t0=Clock::now();
                if(host_io) input.upload(q,raw);
                std::array<vx_event_h,5> e{};for(size_t i=0;i<s.size();++i)e[i]=s[i].enqueue(q);
                CHECK(vx_event_wait_value(e.back(),1,VX_TIMEOUT_INFINITE));
                Bytes y; if(host_io) y=out.download(q);
                auto t1=Clock::now();auto after=mpm(dev,want_cores);Counter d=subtract(after,before);
                for(auto x:e) CHECK(vx_event_release(x));
                if(!host_io) y=out.download(q);
                unsigned bad=mismatch(y,refs[4]);mismatches+=bad;
                std::printf("PIPELINE mode=%s cycles=%llu instrs=%llu host_wall_ms=%.3f final_bit_errors=%u\n",
                    host_io?"host_io":"resident",(unsigned long long)d.cycles,(unsigned long long)d.instrs,ms(t0,t1),bad);
            };
            run_pipeline(false);if(!sweep)run_pipeline(true);
            std::printf("%s total_bit_errors=%u\n",mismatches?"FAILED!":"PASSED!",mismatches);
        }
    }
    CHECK(vx_queue_release(q)); CHECK(vx_device_release(dev));
    return mismatches?1:0;
}
