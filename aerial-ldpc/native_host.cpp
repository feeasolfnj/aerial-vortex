#include <vortex2.h>
#include "native_args.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(expr) do { vx_result_t e=(expr); if (e!=VX_SUCCESS) { \
  std::fprintf(stderr,"Vortex %s: %s\n",#expr,vx_result_string(e)); std::exit(2); } } while (0)

static std::vector<uint32_t> read_words(const std::string& f) {
    std::ifstream in(f,std::ios::binary|std::ios::ate);
    if (!in) std::exit(2);
    auto n=in.tellg(); if (n<0 || n%4) std::exit(2);
    std::vector<uint32_t> a((size_t)n/4);
    in.seekg(0); in.read(reinterpret_cast<char*>(a.data()),n); if (!in) std::exit(2);
    return a;
}

int main(int argc,char** argv) {
    if(argc!=6) return 2;
    constexpr unsigned Z=224,W=7,Kb=22,M=46,N=68,NNZ=316;
    std::string dir=argv[1]; unsigned cases=std::stoul(argv[2]),off=std::stoul(argv[3]);
    unsigned puncture=std::stoul(argv[4]),nt=std::stoul(argv[5]);
    auto in=read_words(dir+"/input.bin"),ref=read_words(dir+"/reference.bin"),table=read_words(dir+"/table.bin");
    if(!cases || puncture>1 || nt<8 || nt%8 || off+cases>in.size()/(Kb*W) ||
       ref.size()/(N*W)!=in.size()/(Kb*W) || table.size()!=M+1+2*NNZ) return 2;

    vx_device_h dev=nullptr; vx_queue_h q=nullptr;
    CHECK(vx_device_open(0,&dev));
    vx_queue_info_t qi={sizeof(qi),nullptr,VX_QUEUE_PRIORITY_NORMAL,0};
    CHECK(vx_queue_create(dev,&qi,&q));
    unsigned skip=puncture?2*W:0,outwords=N*W-skip;
    size_t inbytes=cases*Kb*W*sizeof(uint32_t),outbytes=cases*outwords*sizeof(uint32_t);
    vx_buffer_h src=nullptr,dst=nullptr,tab=nullptr;
    CHECK(vx_buffer_create(dev,inbytes,VX_MEM_READ,&src));
    CHECK(vx_buffer_create(dev,outbytes,VX_MEM_WRITE,&dst));
    CHECK(vx_buffer_create(dev,table.size()*sizeof(uint32_t),VX_MEM_READ,&tab));
    vx_module_h mod=nullptr; vx_kernel_h kern=nullptr;
    CHECK(vx_module_load_file(dev,(dir+"/native.vxbin").c_str(),&mod));
    CHECK(vx_module_get_kernel(mod,"main",&kern));
    native_args_t args{}; args.puncture=puncture;
    CHECK(vx_buffer_address(src,&args.input_addr));
    CHECK(vx_buffer_address(dst,&args.output_addr));
    CHECK(vx_buffer_address(tab,&args.table_addr));
    CHECK(vx_enqueue_write(q,src,0,in.data()+off*Kb*W,inbytes,0,nullptr,nullptr));
    CHECK(vx_enqueue_write(q,tab,0,table.data(),table.size()*sizeof(uint32_t),0,nullptr,nullptr));

    vx_launch_info_t li{};
    li.struct_size=sizeof(li); li.kernel=kern; li.args_host=&args; li.args_size=sizeof(args);
    li.ndim=1; li.grid_dim[0]=cases; li.block_dim[0]=nt; li.lmem_size=N*W*sizeof(uint32_t);
    std::printf("DEVICE=Vortex native BG1 Zc224 cases=%u offset=%u puncture=%u threads_per_block=%u lmem_bytes=%u\n",cases,off,puncture,nt,li.lmem_size);
    vx_event_h launch=nullptr,read=nullptr;
    auto t0=std::chrono::steady_clock::now();
    CHECK(vx_enqueue_launch(q,&li,0,nullptr,&launch));
    CHECK(vx_event_wait_value(launch,1,VX_TIMEOUT_INFINITE));
    auto t1=std::chrono::steady_clock::now();
    std::vector<uint32_t> actual(cases*outwords,0xa5a5a5a5u);
    CHECK(vx_enqueue_read(q,actual.data(),dst,0,outbytes,1,&launch,&read));
    CHECK(vx_event_wait_value(read,1,VX_TIMEOUT_INFINITE));

    unsigned errors=0,syndrome=0;
    for(unsigned cb=0;cb<cases;++cb) {
        for(unsigned i=0;i<outwords;++i) {
            uint32_t a=actual[cb*outwords+i],b=ref[(off+cb)*N*W+skip+i];
            if(a!=b) { if(errors<8) std::fprintf(stderr,"cb=%u word=%u actual=%08x ref=%08x\n",cb,i,a,b); ++errors; }
        }
        auto bit=[&](unsigned c,unsigned t) {
            unsigned i=c*W+t/32;
            uint32_t v=i<skip?in[(off+cb)*Kb*W+i]:actual[cb*outwords+i-skip];
            return (v>>(t%32))&1u;
        };
        for(unsigned r=0;r<M;++r) for(unsigned t=0;t<Z;++t) {
            unsigned x=0; for(unsigned e=table[r];e<table[r+1];++e) x^=bit(table[M+1+e],(t+table[M+1+NNZ+e])%Z);
            syndrome+=x;
        }
    }
    vx_event_release(read); vx_event_release(launch); vx_buffer_release(tab); vx_buffer_release(dst); vx_buffer_release(src);
    vx_kernel_release(kern); vx_module_release(mod); vx_queue_release(q);
    CHECK(vx_device_dump_perf(dev,stdout)); vx_device_release(dev);
    double ms=std::chrono::duration<double,std::milli>(t1-t0).count();
    std::printf("RESULT cases=%u output_bits_per_cb=%u compared_bits=%u word_errors=%u syndrome_violations=%u launch_sync_wall_ms=%.3f\n",
                cases,outwords*32,cases*outwords*32,errors,syndrome,ms);
    std::puts((errors||syndrome)?"FAILED!":"PASSED!"); return errors||syndrome?1:0;
}
