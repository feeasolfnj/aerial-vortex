#include <vortex2.h>
#include <VX_types.h>
#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
static void ck(vx_result_t r,const char* s){if(r!=VX_SUCCESS)throw std::runtime_error(std::string(s)+": "+vx_result_string(r));}
#define VX(x) ck((x),#x)
static void need(bool r,const char* s){if(!r)throw std::runtime_error(s);}
static void wait(vx_event_h e){auto x=vx_event_wait_value(e,1,VX_TIMEOUT_INFINITE);auto y=vx_event_release(e);VX(x);VX(y);}
struct Context{vx_device_h d=nullptr;vx_queue_h q=nullptr;~Context(){if(q)vx_queue_release(q);if(d)vx_device_release(d);}void init(){VX(vx_device_open(0,&d));vx_queue_info_t a={sizeof(a),nullptr,VX_QUEUE_PRIORITY_NORMAL,0};VX(vx_queue_create(d,&a,&q));}};
struct Buf{vx_buffer_h h=nullptr;uint64_t a=0;size_t n=0;~Buf(){if(h)vx_buffer_release(h);}void make(Context& c,size_t sz){need(sz>0,"zero buffer");n=sz;VX(vx_buffer_create(c.d,n,VX_MEM_READ|VX_MEM_WRITE,&h));VX(vx_buffer_address(h,&a));}void put(Context& c,const void* p,size_t sz){need(p&&sz==n,"write size");vx_event_h e;VX(vx_enqueue_write(c.q,h,0,p,n,0,nullptr,&e));wait(e);}void get(Context& c,void* p,size_t sz){need(p&&sz==n,"read size");vx_event_h e;VX(vx_enqueue_read(c.q,p,h,0,n,0,nullptr,&e));wait(e);}};
struct Mod{vx_module_h m=nullptr;vx_kernel_h k=nullptr;~Mod(){if(k)vx_kernel_release(k);if(m)vx_module_release(m);}void load(Context& c,const std::string& p){VX(vx_module_load_file(c.d,p.c_str(),&m));VX(vx_module_get_kernel(m,"main",&k));}void run(Context& c,const void* a,size_t sz,unsigned blocks,unsigned nt,unsigned mem){vx_launch_info_t l{};l.struct_size=sizeof(l);l.kernel=k;l.args_host=a;l.args_size=sz;l.ndim=1;l.grid_dim[0]=blocks;l.block_dim[0]=nt;l.lmem_size=mem;vx_event_h e;VX(vx_enqueue_launch(c.q,&l,0,nullptr,&e));wait(e);}};
struct Dev{Context c;std::vector<std::unique_ptr<Mod>>s;unsigned cores=0,warps=0,threads=0,nt=0;
    void init(const char* r,unsigned n){need(n==8||n==17||n==31,"invalid module count");c.init();uint64_t x,y,z;VX(vx_device_query(c.d,VX_CAPS_NUM_CORES,&x));VX(vx_device_query(c.d,VX_CAPS_NUM_WARPS,&y));VX(vx_device_query(c.d,VX_CAPS_NUM_THREADS,&z));cores=x;warps=y;threads=z;nt=std::min<uint64_t>(y*z,128);need(nt>=8&&!(nt&(nt-1)),"unsupported SIMT geometry");for(unsigned i=0;i<n;++i){auto m=std::make_unique<Mod>();m->load(c,std::string(r)+"/stage"+std::to_string(i)+".vxbin");s.push_back(std::move(m));}}
    std::vector<uint64_t> count(){std::vector<uint64_t>x(cores);for(unsigned i=0;i<cores;++i)VX(vx_device_mpm_query(c.d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MCYCLE,i,&x[i]));return x;}
    uint64_t run(unsigned stage,const void* a,size_t sz,unsigned n,unsigned m){need(stage<s.size()&&n&&sz,"launch args");auto x=count();s[stage]->run(c,a,sz,n,nt,m);auto y=count();uint64_t max=0;for(unsigned i=0;i<cores;++i){need(y[i]>=x[i],"counter reset");max=std::max(max,y[i]-x[i]);}return max;}
};
template<class F>int safe(F f){try{f();return 0;}catch(const std::exception& e){std::fprintf(stderr,"mimo: %s\n",e.what());return 1;}catch(...){return 1;}}
extern "C" {
int mimo_create(const char* path,unsigned n,void** out,unsigned* cap){return safe([&]{auto d=std::make_unique<Dev>();d->init(path,n);cap[0]=d->cores;cap[1]=d->warps;cap[2]=d->threads;cap[3]=d->nt;*out=d.release();});}
int mimo_destroy(void* h){return safe([&]{delete static_cast<Dev*>(h);});}
int mimo_alloc(void* h,size_t s,void** out,uint64_t* a){return safe([&]{auto b=std::make_unique<Buf>();b->make(static_cast<Dev*>(h)->c,s);*a=b->a;*out=b.release();});}
int mimo_free(void* b){return safe([&]{delete static_cast<Buf*>(b);});}
int mimo_write(void* h,void* b,const void* p,size_t n){return safe([&]{static_cast<Buf*>(b)->put(static_cast<Dev*>(h)->c,p,n);});}
int mimo_read(void* h,void* b,void* p,size_t n){return safe([&]{static_cast<Buf*>(b)->get(static_cast<Dev*>(h)->c,p,n);});}
int mimo_launch(void* h,unsigned stage,const void* a,size_t sz,unsigned n,unsigned lmem,uint64_t* cy){return safe([&]{*cy=static_cast<Dev*>(h)->run(stage,a,sz,n,lmem);});}
}
