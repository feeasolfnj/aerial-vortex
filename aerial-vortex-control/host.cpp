#include <vortex2.h>
#include <VX_types.h>
#include "args.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
static void ck(vx_result_t r,const char* n){if(r!=VX_SUCCESS)throw std::runtime_error(std::string(n)+": "+vx_result_string(r));}
#define VX(x) ck((x),#x)
static void require(bool v,const char* w){if(!v)throw std::runtime_error(w);}
static void wait(vx_event_h e){auto x=vx_event_wait_value(e,1,VX_TIMEOUT_INFINITE);auto y=vx_event_release(e);VX(x);VX(y);}
struct Context{vx_device_h d=nullptr;vx_queue_h q=nullptr;~Context(){if(q)vx_queue_release(q);if(d)vx_device_release(d);}void init(){VX(vx_device_open(0,&d));vx_queue_info_t a={sizeof(a),nullptr,VX_QUEUE_PRIORITY_NORMAL,0};VX(vx_queue_create(d,&a,&q));}};
struct Buf{vx_buffer_h h=nullptr;uint64_t a=0;size_t n=0;~Buf(){if(h)vx_buffer_release(h);}void create(Context& c,size_t sz){require(sz>0,"zero buffer");n=sz;VX(vx_buffer_create(c.d,n,VX_MEM_READ|VX_MEM_WRITE,&h));VX(vx_buffer_address(h,&a));}void put(Context& c,const void* p,size_t sz){require(p&&sz==n,"write size");vx_event_h e;VX(vx_enqueue_write(c.q,h,0,p,n,0,nullptr,&e));wait(e);}void get(Context& c,void* p,size_t sz){require(p&&sz==n,"read size");vx_event_h e;VX(vx_enqueue_read(c.q,p,h,0,n,0,nullptr,&e));wait(e);}};
struct Mod{vx_module_h m=nullptr;vx_kernel_h k=nullptr;~Mod(){if(k)vx_kernel_release(k);if(m)vx_module_release(m);}void load(Context& c,const std::string& p){VX(vx_module_load_file(c.d,p.c_str(),&m));VX(vx_module_get_kernel(m,"main",&k));}void run(Context& c,const Arg& a,unsigned blocks,unsigned threads,unsigned lmem){vx_launch_info_t l{};l.struct_size=sizeof(l);l.kernel=k;l.args_host=&a;l.args_size=sizeof(a);l.ndim=1;l.grid_dim[0]=blocks;l.block_dim[0]=threads;l.lmem_size=lmem;vx_event_h e;VX(vx_enqueue_launch(c.q,&l,0,nullptr,&e));wait(e);}};
struct Backend{Context c;std::array<Mod,32>mods;uint32_t cores,warps,threads,nt;
    void init(const std::string& path){c.init();uint64_t n,w,t;VX(vx_device_query(c.d,VX_CAPS_NUM_CORES,&n));VX(vx_device_query(c.d,VX_CAPS_NUM_WARPS,&w));VX(vx_device_query(c.d,VX_CAPS_NUM_THREADS,&t));cores=n;warps=w;threads=t;nt=std::min<uint64_t>(128,w*t);require(nt>=8&&!(nt&(nt-1)),"unsupported device");for(unsigned i=0;i<mods.size();++i)mods[i].load(c,path+"/stage"+std::to_string(i)+".vxbin");}
    std::vector<uint64_t> counters(){std::vector<uint64_t> v(cores);for(unsigned i=0;i<cores;++i)VX(vx_device_mpm_query(c.d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MCYCLE,i,&v[i]));return v;}
    uint64_t run(unsigned stage,const Arg& a,unsigned blocks,unsigned lmem){require(stage<mods.size()&&blocks>0,"invalid launch");auto x=counters();mods[stage].run(c,a,blocks,nt,lmem);auto y=counters();uint64_t v=0;for(unsigned i=0;i<cores;++i){require(y[i]>=x[i],"counter reset");v=std::max(v,y[i]-x[i]);}return v;}
};
template<class F> int safe(F f){try{f();return 0;}catch(const std::exception& e){std::fprintf(stderr,"Control Vortex: %s\n",e.what());return 1;}catch(...){return 1;}}
extern "C"{
int cc_create(const char* p,void** h,uint32_t* caps){return safe([&]{require(p&&h&&caps,"null create");auto a=std::make_unique<Backend>();a->init(p);caps[0]=a->cores;caps[1]=a->warps;caps[2]=a->threads;caps[3]=a->nt;*h=a.release();});}
int cc_destroy(void* h){return safe([&]{delete static_cast<Backend*>(h);});}
int cc_alloc(void* h,size_t n,void** b,uint64_t* addr){return safe([&]{require(h&&b&&addr,"null alloc");auto p=std::make_unique<Buf>();p->create(static_cast<Backend*>(h)->c,n);*addr=p->a;*b=p.release();});}
int cc_free(void* b){return safe([&]{delete static_cast<Buf*>(b);});}
int cc_write(void* h,void* b,const void* p,size_t n){return safe([&]{require(h&&b,"null buffer");static_cast<Buf*>(b)->put(static_cast<Backend*>(h)->c,p,n);});}
int cc_read(void* h,void* b,void* p,size_t n){return safe([&]{require(h&&b,"null buffer");static_cast<Buf*>(b)->get(static_cast<Backend*>(h)->c,p,n);});}
int cc_launch(void* h,unsigned stage,const Arg* a,unsigned blocks,unsigned lmem,uint64_t* cy){return safe([&]{require(h&&a&&cy,"null launch");*cy=static_cast<Backend*>(h)->run(stage,*a,blocks,lmem);});}
}
