#include <vortex2.h>
#include <VX_types.h>
#include "args.h"
#include "../aerial-pusch-symbol/args.h"
#include "../aerial-pusch-frontend/args.h"
#include "../aerial-pusch-tx-encoder/args.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(expr) do {vx_result_t rc_=(expr);if(rc_!=VX_SUCCESS){std::fprintf(stderr,"%s: %s\n",#expr,vx_result_string(rc_));std::exit(2);}}while(0)
using Clock=std::chrono::steady_clock;
template<class T>static std::vector<T> read(const std::string& p,size_t n){
    std::ifstream f(p,std::ios::binary|std::ios::ate);if(!f||f.tellg()!=(std::streamoff)(n*sizeof(T))){std::fprintf(stderr,"Invalid input %s\n",p.c_str());std::exit(2);}
    std::vector<T> v(n);f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T));if(!f)std::exit(2);return v;
}
static void wait(vx_event_h e){CHECK(vx_event_wait_value(e,1,VX_TIMEOUT_INFINITE));CHECK(vx_event_release(e));}
struct Buf{
    vx_buffer_h h=nullptr;uint64_t addr=0;size_t bytes=0;
    void init(vx_device_h d,size_t n){bytes=n;CHECK(vx_buffer_create(d,n,VX_MEM_READ|VX_MEM_WRITE,&h));CHECK(vx_buffer_address(h,&addr));}
    template<class T>void put(vx_queue_h q,const std::vector<T>& v){if(v.size()*sizeof(T)!=bytes)std::exit(2);vx_event_h e;CHECK(vx_enqueue_write(q,h,0,v.data(),bytes,0,nullptr,&e));wait(e);}
    template<class T>std::vector<T> get(vx_queue_h q){if(bytes%sizeof(T))std::exit(2);std::vector<T> v(bytes/sizeof(T));vx_event_h e;CHECK(vx_enqueue_read(q,v.data(),h,0,bytes,0,nullptr,&e));wait(e);return v;}
    void poison(vx_queue_h q){put(q,std::vector<uint8_t>(bytes,0xa5));}
    ~Buf(){if(h)vx_buffer_release(h);}
};
struct Count{uint64_t cycles=0,inst=0;};
static std::vector<Count> count(vx_device_h d,unsigned cores){
    std::vector<Count> v(cores);for(unsigned c=0;c<cores;++c){CHECK(vx_device_mpm_query(d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MCYCLE,c,&v[c].cycles));CHECK(vx_device_mpm_query(d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MINSTRET,c,&v[c].inst));}return v;}
static Count diff(const std::vector<Count>& a,const std::vector<Count>& b){Count v;for(size_t i=0;i<a.size();++i){if(a[i].cycles<b[i].cycles||a[i].inst<b[i].inst)std::exit(2);v.cycles=std::max(v.cycles,a[i].cycles-b[i].cycles);v.inst+=a[i].inst-b[i].inst;}return v;}
struct Stage{
    vx_module_h mod=nullptr;vx_kernel_h ker=nullptr;vx_launch_info_t launch{};
    template<class Args>void init(vx_device_h d,const std::string& path,const Args& a,unsigned blocks,unsigned nt,unsigned local){
        CHECK(vx_module_load_file(d,path.c_str(),&mod));CHECK(vx_module_get_kernel(mod,"main",&ker));
        launch.struct_size=sizeof(launch);launch.kernel=ker;launch.args_host=&a;launch.args_size=sizeof(a);launch.ndim=1;launch.grid_dim[0]=blocks;launch.block_dim[0]=nt;launch.lmem_size=local;
    }
    void run(vx_queue_h q){vx_event_h e;CHECK(vx_enqueue_launch(q,&launch,0,nullptr,&e));wait(e);}
    ~Stage(){if(ker)vx_kernel_release(ker);if(mod)vx_module_release(mod);}
};
template<class T>size_t mismatches(const std::vector<T>& a,const std::vector<T>& b){if(a.size()!=b.size())std::exit(2);size_t n=0;for(size_t i=0;i<a.size();++i)n+=a[i]!=b[i];return n;}
static size_t close_check(const char* label,const std::vector<float>& a,const std::vector<float>& b,float atol,float rtol){
    if(a.size()!=b.size())std::exit(2);size_t n=0;float mx=0;for(size_t i=0;i<a.size();++i){float e=std::abs(a[i]-b[i]);mx=std::max(mx,e);n+=!std::isfinite(a[i])||!std::isfinite(b[i])||e>atol+rtol*std::abs(b[i]);}
    std::printf("FRONT_CHECK name=%s errors=%zu values=%zu max_abs=%.9g\n",label,n,a.size(),mx);return n;
}

int main(int argc,char** argv){
    if(argc!=9){std::fprintf(stderr,"usage: host root fixture cores warps threads block input_llr_or_dash crc_mode\n");return 2;}
    std::string root=argv[1],fixture=argv[2],p=root+"/"+fixture,inp=argv[7];
    std::string crc_mode=argv[8];if(crc_mode!="serial"&&crc_mode!="parallel")return 2;
    bool front=inp.rfind("frontend:",0)==0;
    bool resident=inp.rfind("resident:",0)==0||front;
    const char* encoder_path=std::getenv("VORTEX_FRONTEND_ENCODER_ROOT");
    bool enc=front&&encoder_path!=nullptr;
    if(resident&&!front&&fixture!="link50")return 2;
    if(front&&fixture.rfind("link50-front-",0)!=0)return 2;
    unsigned cores=std::stoul(argv[3]),warps=std::stoul(argv[4]),threads=std::stoul(argv[5]),nt=std::stoul(argv[6]);
    decode_args_t base{};unsigned badcrc=0,expected_crc=0;
    std::ifstream profile(p+"/profile.txt");profile>>base.z>>base.a>>base.kprime>>base.e>>base.qm>>base.max_iter>>base.llr_scale>>badcrc>>expected_crc;
    if(!profile||!nt||(nt&(nt-1))||nt>warps*threads||base.a%8||2*(base.kprime-24)!=base.a+24||base.e%base.qm||(enc&&nt%16))return 2;
    unsigned nb=68*base.z;
    auto expected_llr=read<float>(p+"/llr.bin",2*base.e);
    auto llr=inp=="-"||resident?expected_llr:read<float>(inp,2*base.e);
    auto rate=read<float>(p+"/rate.bin",2*nb);
    auto table=read<uint32_t>(p+"/table.bin",47+2*316);
    auto expect_hard=read<uint8_t>(p+"/hard.bin",2*nb);
    auto expect_payload=read<uint8_t>(p+"/payload.bin",base.a/8);
    size_t lli=resident?0:mismatches(llr,expected_llr);
    if(lli){std::fprintf(stderr,"LLR source mismatches=%zu\n",lli);return 2;}
    vx_device_h d;vx_queue_h q;CHECK(vx_device_open(0,&d));uint64_t c,w,t;
    CHECK(vx_device_query(d,VX_CAPS_NUM_CORES,&c));CHECK(vx_device_query(d,VX_CAPS_NUM_WARPS,&w));CHECK(vx_device_query(d,VX_CAPS_NUM_THREADS,&t));
    if(c!=cores||w!=warps||t!=threads)return 2;
    vx_queue_info_t qi={sizeof(qi),nullptr,VX_QUEUE_PRIORITY_NORMAL,0};CHECK(vx_queue_create(d,&qi,&q));
    std::printf("CONFIG fixture=%s z=%u a=%u kprime=%u e=%u qm=%u cores=%u warps=%u threads=%u block=%u max_iter=%u source=%s llr_input_mismatches=%zu crc_mode=%s\n",fixture.c_str(),base.z,base.a,base.kprime,base.e,base.qm,cores,warps,threads,nt,base.max_iter,front?"resident_frontend":(resident?"resident_symbol_kernel":(inp=="-"?"reference":"exported_vortex_symbol_output")),lli,crc_mode.c_str());
    size_t errors=0;bool crc_rejected=false;
    {
        Buf in,app,msg,tab,hard,stats,tb,cbr,tbr,out,cf,tf;
        in.init(d,llr.size()*4);app.init(d,2*nb*4);msg.init(d,2*316*base.z*4);tab.init(d,table.size()*4);
        hard.init(d,2*nb);stats.init(d,16);tb.init(d,base.a+24);cbr.init(d,8);tbr.init(d,4);out.init(d,base.a/8);
        cf.init(d,nt*4);tf.init(d,nt*4);
        auto factors=[&](unsigned len,uint32_t poly){std::vector<uint32_t> v(nt);for(unsigned i=0;i<nt;++i){unsigned right=len-len*(i+1)/nt;uint32_t x=1;for(unsigned j=0;j<right;++j)x=((x<<1)&0xffffffu)^((x>>23)?poly:0u);v[i]=x;}return v;};
        cf.put(q,factors(base.kprime,0x800063u));tf.put(q,factors(base.a+24,0x864cfbu));
        if(resident)in.poison(q);else in.put(q,llr);
        tab.put(q,table);for(auto* b:{&app,&msg,&hard,&stats,&tb,&cbr,&tbr,&out})b->poison(q);
        uint64_t symbol_cycles=0,symbol_inst=0,front_cycles=0,front_inst=0,front_rx_cycles=0,front_rx_inst=0,enc_cycles=0,enc_inst=0;
        std::vector<uint32_t> tx_bits;
        if(resident){
            // Shared device queue and buffer: only RX, H and LUT are uploaded;
            // the symbol kernels write the exact LLR buffer consumed by decoder.
            constexpr unsigned F=600,ALL_RE=7800,VALID_RE=6900,GW=863,CINIT=(1234u<<15)+41;
            std::string sr=front?(std::string(std::getenv("HOME")) + "/vortex-aerial-symbol-20261125"):inp.substr(9),sp=sr+"/link50";
            Buf rx,h,coef,pad,compact,raw,lut,noise_est;
            rx.init(d,14*1272*4);h.init(d,F*8);coef.init(d,F*12);pad.init(d,ALL_RE*16);compact.init(d,VALID_RE*16);raw.init(d,27600*4);lut.init(d,GW*8);
            lut.put(q,read<uint8_t>(sr+"/gold_lut.bin",GW*8));
            if(front){
                constexpr unsigned NP=300;
                std::string fr=inp.substr(9),ff=fr+"/"+fixture;
                Buf bits,scr,dmrs,rx_dmrs,grid,htrue,noise,ls,wfreq,shift,unshift;
                bits.init(d,GW*4);scr.init(d,GW*4);dmrs.init(d,3*NP*8);rx_dmrs.init(d,3*NP*8);grid.init(d,ALL_RE*8);
                htrue.init(d,F*8);noise.init(d,ALL_RE*8);ls.init(d,NP*8);wfreq.init(d,3*24*25*4);shift.init(d,24*8);unshift.init(d,49*8);noise_est.init(d,8);
                tx_bits=read<uint32_t>(ff+"/coded.bin",GW);
                if(enc){
                    Buf payload,etb,ecb,ecode,la,lb,fa0,fb0;
                    payload.init(d,1857);etb.init(d,1860);ecb.init(d,2*968);ecode.init(d,2*68*352/8);
                    la.init(d,256*4);lb.init(d,256*4);fa0.init(d,nt*4);fb0.init(d,nt*4);
                    auto advance=[](uint32_t x,unsigned n,uint32_t poly){for(unsigned j=0;j<n;++j)x=((x<<1)&0xffffffu)^((x>>23)?poly:0u);return x;};
                    auto lut=[&](uint32_t poly){std::vector<uint32_t> v(256);for(unsigned i=0;i<256;++i)v[i]=advance(i<<16,8,poly);return v;};
                    auto fac=[&](unsigned len,uint32_t poly){std::vector<uint32_t> v(nt);for(unsigned i=0;i<nt;++i)v[i]=advance(1,8*(len-len*(i+1)/nt),poly);return v;};
                    la.put(q,lut(0x864cfbu));lb.put(q,lut(0x800063u));fa0.put(q,fac(1857,0x864cfbu));fb0.put(q,fac(930,0x800063u));payload.put(q,expect_payload);
                    for(auto* b:{&etb,&ecb,&ecode,&bits})b->poison(q);
                    std::array<txenc_args_t,4> ea={txenc_args_t{payload.addr,etb.addr,la.addr,fa0.addr},txenc_args_t{etb.addr,ecb.addr,lb.addr,fb0.addr},
                        txenc_args_t{ecb.addr,ecode.addr,tab.addr,0},txenc_args_t{ecode.addr,bits.addr,0,0}};
                    const unsigned eblocks[]={1,2,2,(GW+nt-1)/nt},local[]={nt*4,nt*4,68*11*4,0};const char* enames[]={"tb_crc_and_input_pack","cb_segmentation_crc_filler","ldpc_encode","rate_match_interleave_pack"};
                    std::array<Stage,4> ek;for(unsigned i=0;i<4;++i)ek[i].init(d,std::string(encoder_path)+"/stage"+std::to_string(i)+".vxbin",ea[i],eblocks[i],nt,local[i]);
                    // Independent expected TB/CB/full codeword from GF(2) fixture.
                    std::vector<uint8_t> tb_ref,cb_ref;
                    for(unsigned j=0;j<2;++j){auto p0=expect_hard.begin()+j*nb;tb_ref.insert(tb_ref.end(),p0,p0+7440);cb_ref.insert(cb_ref.end(),p0,p0+7744);}
                    auto pack=[](const std::vector<uint8_t>& v){std::vector<uint32_t> p((v.size()+31)/32,0);for(size_t i=0;i<v.size();++i)p[i/32]|=uint32_t(v[i])<<(i%32);return p;};
                    std::array<std::vector<uint32_t>,4> eref={pack(tb_ref),pack(cb_ref),pack(expect_hard),tx_bits};
                    Buf* eout[]={&etb,&ecb,&ecode,&bits};
                    for(unsigned i=0;i<4;++i){auto a0=count(d,cores);ek[i].run(q);auto a1=count(d,cores);auto v=diff(a1,a0);if(!v.cycles||!v.inst)return 2;
                        enc_cycles+=v.cycles;enc_inst+=v.inst;auto err=mismatches(eout[i]->get<uint32_t>(q),eref[i]);errors+=err;
                        std::printf("ENC_STAGE name=%s cycles=%llu instrs=%llu word_errors=%zu\n",enames[i],(unsigned long long)v.cycles,(unsigned long long)v.inst,err);}
                    std::printf("ENC_TOTAL cycles=%llu instrs=%llu no_host_transfer_to_tx=1\n",(unsigned long long)enc_cycles,(unsigned long long)enc_inst);
                }else bits.put(q,tx_bits);
                htrue.put(q,read<float>(ff+"/htrue.bin",F*2));noise.put(q,read<float>(ff+"/noise.bin",ALL_RE*2));
                wfreq.put(q,read<float>(fr+"/wfreq.bin",3*24*25));shift.put(q,read<float>(fr+"/shift.bin",24*2));unshift.put(q,read<float>(fr+"/unshift.bin",49*2));
                for(auto* b:{&rx,&h,&scr,&dmrs,&rx_dmrs,&grid,&ls,&noise_est})b->poison(q);
                auto fa=[&](uint64_t p0,uint64_t p1,uint64_t p2=0,uint64_t p3=0,uint64_t p4=0){return frontend_args_t{p0,p1,p2,p3,p4,0,0,41,0,CINIT};};
                // RX generates its own pilots from slot/scrambling configuration.
                std::array<frontend_args_t,8> fargs={fa(lut.addr,dmrs.addr),fa(bits.addr,lut.addr,scr.addr),fa(dmrs.addr,scr.addr,grid.addr),fa(grid.addr,htrue.addr,noise.addr,rx.addr),
                    fa(lut.addr,rx_dmrs.addr),fa(rx.addr,rx_dmrs.addr,ls.addr),fa(ls.addr,wfreq.addr,shift.addr,unshift.addr,h.addr),fa(rx.addr,rx_dmrs.addr,h.addr,noise_est.addr)};
                const unsigned kidx[]={0,1,2,3,0,4,5,6},workf[]={57,GW,ALL_RE,14*1272,57,NP,F,nt};
                const char* namesf[]={"tx_dmrs","tx_scramble","tx_qam_resource_map","frequency_channel","rx_dmrs","rx_ls_estimate","rx_wfreq4_interp","rx_noise_estimate"};
                // Stage 0 module is re-used sequentially; don't load two modules
                // at its fixed startup address simultaneously.
                for(unsigned i=0;i<8;++i){Stage fk;fk.init(d,fr+"/stage"+std::to_string(kidx[i])+".vxbin",fargs[i],(workf[i]+nt-1)/nt,nt,i==7?nt*4:0);
                    auto a0=count(d,cores);fk.run(q);auto a1=count(d,cores);auto v=diff(a1,a0);if(!v.cycles||!v.inst)return 2;
                    front_cycles+=v.cycles;front_inst+=v.inst;if(i>=4){front_rx_cycles+=v.cycles;front_rx_inst+=v.inst;}
                    std::printf("FRONT_STAGE name=%s cycles=%llu instrs=%llu\n",namesf[i],(unsigned long long)v.cycles,(unsigned long long)v.inst);}
                // Check independently generated intermediate references; never
                // upload any of these expected outputs into the computed chain.
                errors+=close_check("tx_dmrs",dmrs.get<float>(q),read<float>(ff+"/dmrs.bin",3*NP*2),0,0);
                errors+=close_check("rx_dmrs",rx_dmrs.get<float>(q),read<float>(ff+"/dmrs.bin",3*NP*2),0,0);
                auto scerr=mismatches(scr.get<uint32_t>(q),read<uint32_t>(ff+"/scrambled.bin",GW));errors+=scerr;std::printf("FRONT_CHECK name=scrambled errors=%zu words=%u\n",scerr,GW);
                errors+=close_check("tx_grid",grid.get<float>(q),read<float>(ff+"/grid.bin",2*ALL_RE),0,0);
                auto rxe=mismatches(rx.get<uint32_t>(q),read<uint32_t>(ff+"/rx.bin",14*1272));errors+=rxe;std::printf("FRONT_CHECK name=rx_iq errors=%zu words=%u\n",rxe,14*1272);
                errors+=close_check("ls",ls.get<float>(q),read<float>(ff+"/ls.bin",2*NP),1e-6f,1e-6f);
                auto he=h.get<float>(q),truth=read<float>(ff+"/htrue.bin",F*2);errors+=close_check("h_est",he,read<float>(ff+"/hest.bin",F*2),3e-6f,3e-6f);
                auto ne=noise_est.get<float>(q);errors+=close_check("noise",ne,read<float>(ff+"/noise_est.bin",2),1e-7f,0.003f);
                double hn=0,hd=0;for(size_t i=0;i<he.size();++i){hn+=std::pow(double(he[i])-truth[i],2);hd+=double(truth[i])*truth[i];}
                std::printf("FRONT_QUALITY channel_nmse=%.9g noise_var=%.9g noise_inverse=%.9g\n",hn/hd,ne[0],ne[1]);
                std::printf("FRONT_TOTAL cycles=%llu instrs=%llu rx_cycles=%llu\n",(unsigned long long)front_cycles,(unsigned long long)front_inst,(unsigned long long)front_rx_cycles);
            }else{rx.put(q,read<uint8_t>(sp+"/rx.bin",14*1272*4));h.put(q,read<uint8_t>(sp+"/h.bin",F*8));}
            for(auto* b:{&coef,&pad,&compact,&raw})b->poison(q);
            std::array<symbol_args_t,5> sa={symbol_args_t{pad.addr,compact.addr,0,0,1,CINIT},symbol_args_t{h.addr,coef.addr,front?noise_est.addr:0,0,1,CINIT},
                symbol_args_t{rx.addr,coef.addr,pad.addr,compact.addr,1,CINIT},symbol_args_t{compact.addr,raw.addr,0,0,1,CINIT},symbol_args_t{raw.addr,in.addr,lut.addr,0,1,CINIT}};
            const unsigned work[]={ALL_RE*4,F,ALL_RE,VALID_RE,GW};const char* names[]={"output_buffer_clear","equalizer_coefficients","equalize_llr_fused","llr_layout_and_fp32","gold_descramble"};
            std::array<Stage,5> sk;
            for(unsigned i=0;i<5;++i)sk[i].init(d,sr+"/stage"+std::to_string(i)+".vxbin",sa[i],(work[i]+nt-1)/nt,nt,0);
            for(unsigned i=0;i<5;++i){auto a0=count(d,cores);sk[i].run(q);auto a1=count(d,cores);auto v=diff(a1,a0);if(!v.cycles||!v.inst)return 2;
                symbol_cycles+=v.cycles;symbol_inst+=v.inst;std::printf("SYMBOL_STAGE name=%s cycles=%llu instrs=%llu\n",names[i],(unsigned long long)v.cycles,(unsigned long long)v.inst);}
            std::printf("SYMBOL_TOTAL cycles=%llu instrs=%llu\n",(unsigned long long)symbol_cycles,(unsigned long long)symbol_inst);
            std::printf("RESIDENT_HANDOFF llrs=%u no_host_copy=1\n",27600u);
        }
        auto with=[&](uint64_t p0,uint64_t p1,uint64_t p2,uint64_t p3=0,uint64_t p4=0){auto a=base;a.p0=p0;a.p1=p1;a.p2=p2;a.p3=p3;a.p4=p4;return a;};
        std::array<decode_args_t,4> args={with(in.addr,app.addr,0),with(app.addr,msg.addr,tab.addr,hard.addr,stats.addr),with(hard.addr,tb.addr,cbr.addr,cf.addr),with(tb.addr,out.addr,tbr.addr,tf.addr)};
        std::array<Stage,4> s;const char* names[]={"rate_recovery","ldpc_decode","cb_crc_and_merge","tb_crc_and_pack"};
        unsigned blocks[]={ (2*nb+nt-1)/nt,2,2,1};
        for(unsigned i=0;i<4;++i)s[i].init(d,root+"/stage-"+crc_mode+"-"+std::to_string(i)+".vxbin",args[i],blocks[i],nt,(i==1||(i>=2&&crc_mode=="parallel"))?nt*4:0);
        auto v0=count(d,cores),v1=count(d,cores);if(diff(v1,v0).cycles||diff(v1,v0).inst)return 2;
        uint64_t total=0,inst=0;
        for(unsigned i=0;i<4;++i){
            auto c0=count(d,cores);auto start=Clock::now();s[i].run(q);auto end=Clock::now();auto c1=count(d,cores);auto v=diff(c1,c0);if(!v.cycles||!v.inst)return 2;
            total+=v.cycles;inst+=v.inst;std::printf("STAGE name=%s cycles=%llu instrs=%llu simulator_wall_ms=%.3f\n",names[i],(unsigned long long)v.cycles,(unsigned long long)v.inst,std::chrono::duration<double,std::milli>(end-start).count());
            if(i==0){auto got=app.get<float>(q);
                if(front){
                    // Independent scatter using the actual device LLRs. They
                    // have already been consumed by rate recovery; no host I/O
                    // participates in the handoff.
                    auto actual=in.get<float>(q);rate.assign(2*nb,0.0f);unsigned k=22*base.z,usable=(68-2)*base.z-(k-base.kprime),cols=base.e/base.qm;
                    for(unsigned cb=0;cb<2;++cb){for(unsigned j=0;j<base.e;++j){unsigned pos=j%usable+2*base.z,v=pos<base.kprime?pos:pos+k-base.kprime;
                        unsigned q0=(j%cols)*base.qm+j/cols;rate[cb*nb+v]+=actual[cb*base.e+q0]*base.llr_scale;}
                        for(unsigned v=0;v<nb;++v)rate[cb*nb+v]=(v>=base.kprime&&v<k)?64.0f:std::max(-32.0f,std::min(32.0f,rate[cb*nb+v]));}
                }
                auto err=mismatches(got,rate);errors+=err;std::printf("RATE_CHECK mismatches=%zu vectors=%zu\n",err,got.size());}
            if(i==1){auto got=hard.get<uint8_t>(q);auto st=stats.get<uint32_t>(q);auto err=mismatches(got,expect_hard);unsigned synd[2]={0,0};for(unsigned cb=0;cb<2;++cb)for(unsigned r=0;r<46;++r)for(unsigned t0=0;t0<base.z;++t0){unsigned b=0;for(unsigned e=table[r];e<table[r+1];++e){auto v=table[47+e]*base.z+(t0+table[47+316+e])%base.z;b^=got[cb*nb+v];}synd[cb]+=b!=0;}
                errors+=err+synd[0]+synd[1]+(st[1]!=synd[0])+(st[3]!=synd[1]);std::printf("LDPC_CHECK hard_bit_errors=%zu full_bits=%zu cb0_iter=%u cb1_iter=%u cb0_syndrome=%u cb1_syndrome=%u\n",err,got.size(),st[0],st[2],synd[0],synd[1]);}
            if(i==2){auto crc=cbr.get<uint32_t>(q);errors+=(crc[0]!=0)+(crc[1]!=0);std::printf("CB_CRC cb0=0x%06x cb1=0x%06x\n",crc[0],crc[1]);}
            if(i==3){auto got=out.get<uint8_t>(q);auto crc=tbr.get<uint32_t>(q)[0];auto err=mismatches(got,expect_payload);errors+=err+(crc!=expected_crc);crc_rejected=crc!=0;std::printf("TB_CHECK payload_byte_errors=%zu total_bytes=%zu tb_crc=0x%06x valid=%u\n",err,got.size(),crc,!crc_rejected);}
        }
        std::printf("PROFILE_TOTAL cycles=%llu instrs=%llu\n",(unsigned long long)total,(unsigned long long)inst);
        if(resident){auto check=in.get<float>(q);auto err=front?close_check("final_llr",check,expected_llr,.02f,.005f):mismatches(check,expected_llr);errors+=err;
            std::printf("RESIDENT_LLR_CHECK mismatches=%zu llrs=%zu\n",err,check.size());
            if(front){unsigned harderr=0;for(size_t i=0;i<check.size();++i)harderr+=(check[i]<0)!=bool((tx_bits[i/32]>>(i%32))&1u);std::printf("PRE_DECODING hard_bit_errors=%u bits=%zu\n",harderr,check.size());}
            std::printf("RECEIVER_TOTAL cycles=%llu instrs=%llu\n",(unsigned long long)(total+symbol_cycles+front_rx_cycles),(unsigned long long)(inst+symbol_inst+front_rx_inst));
            if(front)std::printf("LINK_TOTAL cycles=%llu instrs=%llu\n",(unsigned long long)(total+symbol_cycles+front_cycles),(unsigned long long)(inst+symbol_inst+front_inst));}
        if(enc)std::printf("TB_TO_TB_TOTAL cycles=%llu instrs=%llu\n",(unsigned long long)(total+symbol_cycles+front_cycles+enc_cycles),(unsigned long long)(inst+symbol_inst+front_inst+enc_inst));
    }
    CHECK(vx_queue_release(q));CHECK(vx_device_release(d));
    bool pass=errors==0&&crc_rejected==(badcrc!=0);std::printf("%s errors=%zu crc_rejected=%u\n",pass?(badcrc?"EXPECTED_INVALID_TB_REJECTED":"PASSED!"):"FAILED!",errors,crc_rejected);return pass?0:1;
}
