#!/usr/bin/env python3
"""Independent XSAI-workload alignment experiments; no production kernel overwrites."""
import sys,os,pathlib,subprocess,importlib.util,json
import profile_hosts as prev
P=pathlib.Path;home=P.home();repo=prev.repo;rt=prev.rt;tools=prev.tools;base=prev.base
out=prev.path_env('AERIAL_ALIGNED_OUT',prev.out/'aligned');out.mkdir(parents=True,exist_ok=True)
logs=prev.path_env('AERIAL_ALIGNED_LOGS',out/'logs');logs.mkdir(parents=True,exist_ok=True);prev.logs=logs
old=prev.out
deps=prev.deps;sys.path.insert(0,str(deps))
import numpy as np
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def prepare_decoder():
    d=out/'decoder';d.mkdir(exist_ok=True);orig=prev.dec
    for i in range(4):
        n=f'stage-parallel-{i}.vxbin';p=d/n
        prev.ensure_link(p,orig/n)
    # Actual historic XSAI 50-RB/MCS14 benchmark shape from archived run.log:
    # 30,000 coded bits, 16,136 TB bits, BG1/Z384, two CBs, 20 dB, 8-bit LLR.
    z,a,e,qm=384,16136,15000,4;kprime=(a+24)//2+24
    p=load('decoder_prepare',repo/'aerial-pusch-decoder/prepare.py')
    table,edges=p.graph(prev.sdk/'cuPHY/src/cuphy/error_correction/nrLDPC.cuh',z)
    rng=np.random.default_rng(20261022);payload=rng.integers(0,256,a//8,dtype=np.uint8)
    tb=p.append_crc(np.unpackbits(payload,bitorder='big'),0x864cfb)
    cb=np.array([np.pad(p.append_crc(block,0x800063),(0,22*z-kprime)) for block in tb.reshape(2,-1)],np.uint8)
    c=p.encode(z,edges,cb);final=p.rm(c,z,kprime,e,qm)
    sig=1/np.sqrt(2*10**(20/10));y=(1-2*final.astype(np.float64))+rng.normal(0,sig,final.size)
    # XSAI uses 8-bit saturation and step sigma/16. Independent RNG,
    # not claimed to be the exact original OAI random bit/gaussian sequence.
    llr=np.clip(np.rint(y/(sig/16)),-128,127).astype(np.float32)
    # Vortex's internal FP32 min-sum convention clips APP to 32; feed 8-bit
    # integer magnitudes as float and keep the existing rate recovery scaling.
    f=p.fixture(d,'xsai50',z,a,kprime,e,qm,1.0,table,payload,c,final,llr,note='XSAI 50 RB MCS14 shape, BPSK AWGN20 dB quantized to 8 bit; independent seeded payload/noise')
    a=f/'profile.txt';a.write_text(a.read_text().replace(' 12 ',' 5 '))
    j=f/'fixture.json';m=json.loads(j.read_text());m['max_iterations']=5;j.write_text(json.dumps(m,indent=2)+'\n')
    # Shared noiseless reference mode, for exact codeword workload checks.
    prev.ensure_link(d/'z224',orig/'z224')

def prepare_llr():
    d=out/'llr';d.mkdir(exist_ok=True);src=repo/'aerial-pusch-symbol'
    # Aerial variant: 600 pre-equalized complex samples (one non-DMRS
    # symbol), same half-rounding arithmetic and coefficients as original.
    original=prev.sym/'seed20261022'
    raw=np.fromfile(original/'rx.bin',np.float16).reshape(14,1272,2)[1,:600].astype(np.float32)
    coeff=np.fromfile(original/'coef_strict.bin',np.float32).reshape(600,3)
    r,q=raw[:,0],raw[:,1];cr,ci=coeff[:,0],coeff[:,1]
    zr=(r.astype(np.float64)*cr.astype(np.float64)+(-ci*q).astype(np.float64)).astype(np.float32)
    zi=(q.astype(np.float64)*cr.astype(np.float64)+(ci*r).astype(np.float64)).astype(np.float32)
    rx=np.stack((zr,zi),axis=-1).astype(np.float16).view(np.uint32).reshape(600)
    coef=coeff[:,2].copy()
    ref=np.fromfile(original/'padded_strict.bin',np.uint32).reshape(13,600,4)[1,:,:2].copy()
    rx.tofile(d/'aerial-rx.bin');coef.tofile(d/'aerial-param.bin');ref.tofile(d/'aerial-ref.bin')
    # Exact XSAI default xorshift input: 608-padded IQ and thresholds; only
    # 600 positions (2400 LLR) computed. Match independent fixed-point formula.
    state=20261022
    def rng():
        nonlocal state
        state^=(state<<13)&0xffffffff;state^=state>>17;state^=(state<<5)&0xffffffff;return state
    r=[];m=[]
    for _ in range(1216):r.append((rng()&4095)-2048);m.append(1+(rng()&2047))
    r=np.array(r,np.int16).reshape(608,2);m=np.array(m,np.int16).reshape(608,2)
    expected=np.column_stack((r[:600],m[:600]-np.abs(r[:600]))).astype(np.int16)
    r.tofile(d/'xsai-rx.bin');m.tofile(d/'xsai-param.bin');expected.tofile(d/'xsai-ref.bin')
    k=(src/'kernel.cpp').read_text();helpers=k[:k.index('static inline uint32_t reverse32')]
    body='''__kernel void kernel_main(symbol_args_t* __UNIFORM__ a){
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=600)return;
#if ALIGN_AERIAL
  uint32_t p=reinterpret_cast<const uint32_t*>(a->p0)[i];
  float x=from_half(uint16_t(p)), y=from_half(uint16_t(p>>16));
  const float a2=round_half(2.0f*.3162f);float n=round_half(2.0f*reinterpret_cast<const float*>(a->p1)[i]);float k=round_half(n*a2);
  auto o=reinterpret_cast<uint32_t*>(a->p2)+2*i;
  o[0]=pair(to_half(k*x),to_half(k*y));o[1]=pair(to_half(round_half(a2-absolute(x))*k),to_half(round_half(a2-absolute(y))*k));
#else
  auto x=reinterpret_cast<const int16_t*>(a->p0)+2*i;auto m=reinterpret_cast<const int16_t*>(a->p1)+2*i;
  int r=x[0],q=x[1];auto o=reinterpret_cast<int16_t*>(a->p2)+4*i;
  o[0]=r;o[1]=q;o[2]=m[0]-(r<0?-r:r);o[3]=m[1]-(q<0?-q:q);
#endif
}'''
    (d/'llr.cpp').write_text(helpers+body)
    clang=str(tools/'llvm-vortex/bin/clang++'); b=base/'build'
    flags=[clang,'--target=riscv32-unknown-elf','--sysroot='+str(tools/'riscv32-gnu-toolchain/riscv32-unknown-elf'),'--gcc-toolchain='+str(tools/'riscv32-gnu-toolchain'),'-Xclang','-target-feature','-Xclang','+xvortex','-Xclang','-target-feature','-Xclang','+zicond','-mllvm','-disable-loop-idiom-all','-march=rv32imaf','-mabi=ilp32f','-O3','-mcmodel=medany','-fno-rtti','-fno-exceptions','-ffp-contract=off','-nostartfiles','-nostdlib','-fdata-sections','-ffunction-sections','-D__VORTEX__','-DNDEBUG','-DVX_CFG_XLEN=32','-DVX_CFG_XLEN_32','-I'+str(base/'sw/kernel/include'),'-I'+str(b/'sw'),'-I'+str(b/'hw'),'-I'+str(base/'sw/common'),'-I'+str(src)]
    links=['-Wl,-Bstatic,--gc-sections,-T,'+str(base/'sw/kernel/scripts/link32.ld')+',--defsym=STARTUP_ADDR=0x81020000',str(b/'sw/kernel/libvortex2.a'),'-L'+str(tools/'libc32/lib'),'-lm','-lc',str(tools/'libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a')]
    def call(q):subprocess.run(q,cwd=d,check=True)
    for mode,flag in [('xsai',0),('aerial',1)]:
        call(flags+[f'-DALIGN_AERIAL={flag}','-c','llr.cpp','-o','llr.o'])
        call(flags+['-DNEED_GP','-DNEED_TLS','-DNEED_INITFINI','-DKMU_ENABLE','-c',str(base/'sw/kernel/src/vx_start.S'),'-o','start.o'])
        call(flags+['start.o','llr.o']+links+['-o','pre.elf'])
        start=subprocess.check_output(['bash',str(base/'sw/kernel/scripts/kernel_startup.sh'),str(tools/'llvm-vortex/bin/llvm-objdump'),'pre.elf'],cwd=d,text=True).split()
        call(flags+start+['-DKMU_ENABLE','-c',str(base/'sw/kernel/src/vx_start.S'),'-o','start.o']);call(flags+['start.o','llr.o']+links+['-o',mode+'.elf'])
        subprocess.run(['python3',str(base/'sw/kernel/scripts/vxbin.py'),mode+'.elf',mode+'.vxbin'],cwd=d,env={**os.environ,'OBJCOPY':str(tools/'llvm-vortex/bin/llvm-objcopy')},check=True)
    # Reuse existing host Buffer, event/queue and module code, add minimal microtest.
    s=(src/'host.cpp').read_text();s='#include "profile.h"\n'+s[:s.index('int main(')]+'''int main(int argc,char**argv){
      if(argc!=3)return 2;std::string root=argv[1],mode=argv[2];
      auto rx=read_bytes(root+"/"+mode+"-rx.bin",mode=="xsai"?2432:2400);
      auto p=read_bytes(root+"/"+mode+"-param.bin",mode=="xsai"?2432:2400);
      auto ref=read_bytes(root+"/"+mode+"-ref.bin",4800);
      vx_device_h dev=nullptr;vx_queue_h q=nullptr;CHECK(vx_device_open(0,&dev));
      vx_queue_info_t qi={sizeof(qi),nullptr,VX_QUEUE_PRIORITY_NORMAL,0};CHECK(vx_queue_create(dev,&qi,&q));
      size_t errors=0;{Buffer drx,dp,output;drx.alloc(dev,rx.size(),VX_MEM_READ);dp.alloc(dev,p.size(),VX_MEM_READ);output.alloc(dev,ref.size(),VX_MEM_READ|VX_MEM_WRITE);
      drx.upload(q,rx);dp.upload(q,p);output.upload(q,Bytes(ref.size(),0xa5));
      symbol_args_t a{drx.addr,dp.addr,output.addr,0,1,0};Stage stage;stage.init(dev,"llr600",root+"/"+mode+".vxbin",a,600,128);
      auto c0=mpm(dev,2);diagnostic::Scope detail(dev,"llr600");wait_release(stage.launch(q));detail.done();auto c1=mpm(dev,2);auto count=delta(c1,c0);
      auto got=output.download(q);for(size_t i=0;i<ref.size()/2;++i)errors+=get<uint16_t>(got,i)!=get<uint16_t>(ref,i);
      std::printf("STAGE name=llr600 cycles=%llu instrs=%llu compared_values=2400 errors=%zu\\n",(unsigned long long)count.cycles,(unsigned long long)count.instrs,errors);
      }CHECK(vx_queue_release(q));CHECK(vx_device_release(dev));std::printf("%s errors=%zu\\n",errors?"FAILED!":"PASSED!",errors);return errors?1:0;
    }'''
    (d/'host.cpp').write_text(s)
    subprocess.run(['g++','-std=c++17','-O2','-I'+str(src),'-I'+str(old),'-I'+str(base/'sw/runtime/include'),'-I'+str(base/'sw/kernel/include'),'-I'+str(b/'sw'),str(d/'host.cpp'),'-L'+str(rt),'-lvortex','-o',str(d/'host')],check=True)

def prepare_decoder24():
    # Native XSAI default 24 RB, MCS14, 13 symbols, one 6-RE/RB DMRS:
    # G=14400, N_info=G*553/1024, 38.214 large-TBS rounding -> TBS=7808.
    # Single BG1 CB (no CB CRC), TB CRC24A, Zc384.
    d=out/'decoder24';d.mkdir(exist_ok=True);src=repo/'aerial-pusch-decoder';orig=prev.dec
    z,a,e,qm,kprime=384,7808,14400,4,7832
    p=load('decoder_prepare24',src/'prepare.py');table,edges=p.graph(prev.sdk/'cuPHY/src/cuphy/error_correction/nrLDPC.cuh',z)
    rng=np.random.default_rng(20261022);payload=rng.integers(0,256,a//8,dtype=np.uint8);tb=p.append_crc(np.unpackbits(payload,bitorder='big'),0x864cfb)
    cb=np.pad(tb,(0,22*z-kprime))[None,:];c=p.encode(z,edges,cb)
    x=np.r_[c[0,2*z:kprime],c[0,22*z:]];final=x[np.arange(e)%len(x)].reshape(qm,e//qm).T.reshape(-1)
    sig=1/np.sqrt(200);y=(1-2*final.astype(np.float64))+rng.normal(0,sig,e);llr=np.clip(np.rint(y/(sig/16)),-128,127).astype(np.float32)
    app=np.zeros(68*z,np.float32);idx=np.r_[np.arange(2*z,kprime),np.arange(22*z,68*z)];vals=llr.reshape(e//qm,qm).T.reshape(-1)
    for i,v in enumerate(vals):app[idx[i%len(idx)]]+=v
    app=np.clip(app,-32,32);app[kprime:22*z]=64
    for n,v in [('table',table),('llr',llr),('rate',app),('hard',c),('payload',payload)]:np.asarray(v).tofile(d/(n+'.bin'))
    for i in (1,3):
        n=f'stage-parallel-{i}.vxbin';q=d/n
        prev.ensure_link(q,orig/n)
    # Only rate recovery grid guard differs from the existing two-CB kernel.
    k=(src/'kernel.cpp').read_text();k=prev.replace(k,'if(i>=2*nb)return;','if(i>=nb)return;');(d/'kernel.cpp').write_text(k)
    clang=str(tools/'llvm-vortex/bin/clang++');b=base/'build'
    flags=[clang,'--target=riscv32-unknown-elf','--sysroot='+str(tools/'riscv32-gnu-toolchain/riscv32-unknown-elf'),'--gcc-toolchain='+str(tools/'riscv32-gnu-toolchain'),'-Xclang','-target-feature','-Xclang','+xvortex','-Xclang','-target-feature','-Xclang','+zicond','-mllvm','-disable-loop-idiom-all','-march=rv32imaf','-mabi=ilp32f','-O3','-mcmodel=medany','-fno-rtti','-fno-exceptions','-ffp-contract=off','-nostartfiles','-nostdlib','-fdata-sections','-ffunction-sections','-D__VORTEX__','-DNDEBUG','-DVX_CFG_XLEN=32','-DVX_CFG_XLEN_32','-I'+str(base/'sw/kernel/include'),'-I'+str(b/'sw'),'-I'+str(b/'hw'),'-I'+str(base/'sw/common'),'-I'+str(src)]
    links=['-Wl,-Bstatic,--gc-sections,-T,'+str(base/'sw/kernel/scripts/link32.ld')+',--defsym=STARTUP_ADDR=0x82000000',str(b/'sw/kernel/libvortex2.a'),'-L'+str(tools/'libc32/lib'),'-lm','-lc',str(tools/'libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a')]
    def call(q):subprocess.run(q,cwd=d,check=True)
    call(flags+['-DDEC_STAGE=0','-DDEC_PARALLEL_CRC=1','-c','kernel.cpp','-o','kernel.o']);call(flags+['-DNEED_GP','-DNEED_TLS','-DNEED_INITFINI','-DKMU_ENABLE','-c',str(base/'sw/kernel/src/vx_start.S'),'-o','start.o']);call(flags+['start.o','kernel.o']+links+['-o','pre.elf']);start=subprocess.check_output(['bash',str(base/'sw/kernel/scripts/kernel_startup.sh'),str(tools/'llvm-vortex/bin/llvm-objdump'),'pre.elf'],cwd=d,text=True).split();call(flags+start+['-DKMU_ENABLE','-c',str(base/'sw/kernel/src/vx_start.S'),'-o','start.o']);call(flags+['start.o','kernel.o']+links+['-o','stage0.elf'])
    subprocess.run(['python3',str(base/'sw/kernel/scripts/vxbin.py'),'stage0.elf','stage-parallel-0.vxbin'],cwd=d,env={**os.environ,'OBJCOPY':str(tools/'llvm-vortex/bin/llvm-objcopy')},check=True)
    s=(src/'host.cpp').read_text();s='#include "profile.h"\n'+s[:s.index('int main(')]+'''int main(int argc,char**argv){
      if(argc!=2)return 2;std::string root=argv[1];constexpr unsigned z=384,a=7808,kprime=7832,e=14400,nb=68*z,nt=128;
      auto llr=read<float>(root+"/llr.bin",e);auto rate=read<float>(root+"/rate.bin",nb);auto table=read<uint32_t>(root+"/table.bin",47+2*316);auto expect=read<uint8_t>(root+"/hard.bin",nb);auto payload=read<uint8_t>(root+"/payload.bin",a/8);
      vx_device_h d;vx_queue_h q;CHECK(vx_device_open(0,&d));vx_queue_info_t qi={sizeof(qi),nullptr,VX_QUEUE_PRIORITY_NORMAL,0};CHECK(vx_queue_create(d,&qi,&q));size_t errors=0;
      std::puts("CONFIG rb=24 mcs=14 z=384 a=7808 kprime=7832 e=14400 qm=4 cb=1 max_iter=5 snr=20");
      {Buf in,app,msg,tab,hard,stats,tbr,out,tf;in.init(d,e*4);app.init(d,nb*4);msg.init(d,316*z*4);tab.init(d,table.size()*4);hard.init(d,nb);stats.init(d,8);tbr.init(d,4);out.init(d,a/8);tf.init(d,nt*4);
      in.put(q,llr);tab.put(q,table);for(auto*b:{&app,&msg,&hard,&stats,&tbr,&out})b->poison(q);
      std::vector<uint32_t> factors(nt);for(unsigned i=0;i<nt;++i){unsigned right=kprime-kprime*(i+1)/nt;uint32_t x=1;for(unsigned j=0;j<right;++j)x=((x<<1)&0xffffffu)^((x>>23)?0x864cfbu:0u);factors[i]=x;}tf.put(q,factors);
      decode_args_t b{};b.z=z;b.a=a;b.kprime=kprime;b.e=e;b.qm=4;b.max_iter=5;b.llr_scale=1.0f;
      auto with=[&](uint64_t p0,uint64_t p1,uint64_t p2,uint64_t p3=0,uint64_t p4=0){auto v=b;v.p0=p0;v.p1=p1;v.p2=p2;v.p3=p3;v.p4=p4;return v;};
      std::array<decode_args_t,3> args={with(in.addr,app.addr,0),with(app.addr,msg.addr,tab.addr,hard.addr,stats.addr),with(hard.addr,out.addr,tbr.addr,tf.addr)};
      const char*names[]={"rate_recovery","ldpc_decode","tb_crc_and_pack"};unsigned stages[]={0,1,3},blocks[]={(nb+nt-1)/nt,1,1};uint64_t cycles=0,instrs=0;
      for(unsigned i=0;i<3;++i){Stage s;s.init(d,root+"/stage-parallel-"+std::to_string(stages[i])+".vxbin",args[i],blocks[i],nt,i?nt*4:0);auto c0=count(d,2);diagnostic::Scope probe(d,names[i]);s.run(q);probe.done();auto c1=count(d,2);auto v=diff(c1,c0);cycles+=v.cycles;instrs+=v.inst;std::printf("STAGE name=%s cycles=%llu instrs=%llu\\n",names[i],(unsigned long long)v.cycles,(unsigned long long)v.inst);
      if(i==0){auto h=app.get<float>(q);errors+=mismatches(h,rate);}if(i==1){auto h=hard.get<uint8_t>(q);auto st=stats.get<uint32_t>(q);auto er=mismatches(h,expect);errors+=er+st[1];std::printf("LDPC_CHECK errors=%zu iter=%u syndrome=%u\\n",er,st[0],st[1]);}if(i==2){errors+=mismatches(out.get<uint8_t>(q),payload)+(tbr.get<uint32_t>(q)[0]!=0);}}
      std::printf("PROFILE_TOTAL cycles=%llu instrs=%llu\\n",(unsigned long long)cycles,(unsigned long long)instrs);}
      CHECK(vx_queue_release(q));CHECK(vx_device_release(d));std::printf("%s errors=%zu\\n",errors?"FAILED!":"PASSED!",errors);return errors?1:0;}
    ''';(d/'host.cpp').write_text(s)
    subprocess.run(['g++','-std=c++17','-O2','-I'+str(src),'-I'+str(old),'-I'+str(base/'sw/runtime/include'),'-I'+str(base/'sw/kernel/include'),'-I'+str(b/'sw'),str(d/'host.cpp'),'-L'+str(rt),'-lvortex','-o',str(d/'host')],check=True)

def tests(which):
    dec,front,sym=prev.dec,prev.front,prev.sym
    phy={'symbol':([old/'symbol_host',sym,'seed20261022',2,4,32,1,128],{}),
        'estimation':([old/'decoder_host',dec,'link50-front-selective',2,4,32,128,'frontend:'+str(front),'parallel'],{}),
        'decoder50':([old/'decoder_host',out/'decoder','xsai50',2,4,32,128,'-','parallel'],{}),
        'decoder224':([old/'decoder_host',out/'decoder','z224',2,4,32,128,'-','parallel'],{}),
        'decoder24':([out/'decoder24/host',out/'decoder24'],{}),
        'llr_aerial':([out/'llr/host',out/'llr','aerial'],{}),'llr_xsai':([out/'llr/host',out/'llr','xsai'],{}),
        'measurement':(['python3','-u',str(repo/'aerial-vortex-measurement/test_measurement.py'),'--quick'],{'VORTEX_MEAS_ROOT':str(old/'meas'),'PYTHONPATH':':'.join(map(str,[repo/'aerial-vortex-measurement',repo/'aerial-reference',deps]))}),
        'measurement_aerial1':(['python3','-u',str(P(__file__).with_name('test_measurement_aligned.py'))],{'VORTEX_MEAS_ROOT':str(old/'meas'),'PYTHONPATH':':'.join(map(str,[repo/'aerial-vortex-measurement',repo/'aerial-reference',deps]))}),
        'fft':(['python3','-u',str(P(__file__).with_name('test_fft_aligned.py'))],{'VORTEX_FFT_ROOT':str(old/'fft'),'PYTHONPATH':':'.join(map(str,[repo/'aerial-vortex-fft',repo/'aerial-reference',deps]))})}
    if which==['all']:which=['encoding',*phy]
    for case in which:
        if case=='encoding':
            data=prev.encoding_data
            cmd=[old/'full_host_profile',data,'seed20261022','packed',2,4,32,1,128,prev.encoding_kernels]
            for kind in ['base','detail-1','detail-2','detail-3']:prev.run(case+'-'+kind,cmd,{'AERIAL_FULL_PROFILE':'1'} if kind!='base' else {})
            continue
        cmd,e=phy[case]
        for kind in ['base','detail-1','detail-2','detail-3']:prev.run(case+'-'+kind,cmd,{**e,**({'AERIAL_PHY_PROFILE':'1'} if kind!='base' else {})})

if __name__=='__main__':
    if len(sys.argv)<2 or sys.argv[1] in ('-h','--help'):
        print('Usage: run_aligned.py prepare | all | encoding decoder24 decoder50 decoder224 estimation symbol measurement measurement_aerial1 llr_xsai llr_aerial fft')
    elif sys.argv[1]=='prepare':prev.prepare();prepare_decoder();prepare_llr();prepare_decoder24()
    elif sys.argv[1]=='prepare24':prepare_decoder24()
    else:tests(sys.argv[1:])
