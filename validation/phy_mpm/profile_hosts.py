#!/usr/bin/env python3
"""Run isolated copies of existing Aerial-Vortex hosts with optional SimX MPM."""
import os, pathlib, subprocess, re, json, sys, shutil
P=pathlib.Path
home=P.home()
def path_env(name, default):
    return P(os.environ.get(name,str(default))).expanduser().resolve()
repo=P(__file__).resolve().parents[2]
out=path_env('AERIAL_PHY_PROFILE_OUT',home/'vortex-phy-mpm')
logs=path_env('AERIAL_PHY_PROFILE_LOGS',out/'logs-original')
base=path_env('VORTEX_ROOT',home/'vortex')
tools=path_env('VORTEX_TOOLS',home/'vortex-tools')
rt=path_env('VORTEX_RUNTIME',home/'vortex-aerial-sweep-20261125/c2-w4-t32/runtime')
sdk=path_env('AERIAL_SDK',home/'aerial-cuda-accelerated-ran')
encoding_data=path_env('AERIAL_FULL_DATA',home/'vortex-aerial-full-20261125')
encoding_kernels=path_env('AERIAL_FULL_KERNELS',encoding_data/'sweep-kernels/nt128')
sym=path_env('VORTEX_SYMBOL_DATA',home/'vortex-aerial-symbol-20261125')
dec=path_env('VORTEX_DECODER_DATA',home/'vortex-aerial-decoder-20261125')
front=path_env('VORTEX_FRONTEND_DATA',home/'vortex-aerial-frontend-20261125')
measurement_data=path_env('VORTEX_MEAS_DATA',home/'vortex-measurement-20261126')
fft_data=path_env('VORTEX_FFT_DATA',home/'vortex-fft-20261126')
deps=path_env('AERIAL_PROFILE_PYTHON_DEPS',home/'vortex-aerial-ldpc-20261125/python-deps')
out.mkdir(parents=True,exist_ok=True); logs.mkdir(parents=True,exist_ok=True)
source=(repo/'aerial-ldpc/full/full_host.cpp').read_text()
section=source[source.index('struct ProfileField'):source.index('static void wait_release',source.index('struct ProfileField'))]
section=section.replace('CHECK(vx_device_mpm_query', 'MPM_CHECK(vx_device_mpm_query')
header='''#pragma once
#include <vortex2.h>
#include <VX_types.h>
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#define MPM_CHECK(expr) do { if((expr)!=VX_SUCCESS){ std::fprintf(stderr,"MPM query failed: %s\\n",#expr); std::exit(2); }} while(0)
namespace diagnostic {
'''+section+'''
struct Scope {
  vx_device_h d; const char* name; bool enabled; uint64_t cores=0,warps=0,threads=0,socket=0,width=0;
  Profile before{}; std::array<uint64_t,2> cycles{},instrs{};
  Scope(vx_device_h dev,const char* label):d(dev),name(label),enabled(std::getenv("AERIAL_PHY_PROFILE")!=nullptr){
    if(!enabled)return;
    const auto* driver=std::getenv("VORTEX_DRIVER"); if(!driver||std::string(driver)!="simx")std::exit(2);
    MPM_CHECK(vx_device_query(d,VX_CAPS_NUM_CORES,&cores)); MPM_CHECK(vx_device_query(d,VX_CAPS_NUM_WARPS,&warps));
    MPM_CHECK(vx_device_query(d,VX_CAPS_NUM_THREADS,&threads)); MPM_CHECK(vx_device_query(d,VX_CAPS_SOCKET_SIZE,&socket)); MPM_CHECK(vx_device_query(d,VX_CAPS_ISSUE_WIDTH,&width));
    if(cores!=2||warps!=4||threads!=32||!socket||!width)std::exit(2);
    before=profile(d,cores,socket);
    for(unsigned i=0;i<cores;++i){MPM_CHECK(vx_device_mpm_query(d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MCYCLE,i,&cycles[i]));MPM_CHECK(vx_device_mpm_query(d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MINSTRET,i,&instrs[i]));}
  }
  void done(){if(!enabled)return;uint64_t c=0,n=0;
    for(unsigned i=0;i<cores;++i){uint64_t x=0,y=0;MPM_CHECK(vx_device_mpm_query(d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MCYCLE,i,&x));MPM_CHECK(vx_device_mpm_query(d,VX_DCR_MPM_CLASS_BASE,VX_CSR_MINSTRET,i,&y));if(x<cycles[i]||y<instrs[i])std::exit(2);c=std::max(c,x-cycles[i]);n+=y-instrs[i];}
    if(!c||!n)std::exit(2);
    std::printf("MPM_BASE name=%s cycles=%llu instrs=%llu cores=%llu warps=%llu threads=%llu issue_width=%llu\\n",name,(unsigned long long)c,(unsigned long long)n,(unsigned long long)cores,(unsigned long long)warps,(unsigned long long)threads,(unsigned long long)width);
    print_profile(name,before,profile(d,cores,socket));std::fflush(stdout);
  }
};
}
'''
(out/'profile.h').write_text(header)
def replace(s,old,new):
    if s.count(old)!=1: raise RuntimeError((old,s.count(old)))
    return s.replace(old,new)
def compile_host(module, edits, target, shared=False):
    d=repo/module
    s=(d/'host.cpp').read_text()
    # Copy into isolated directory; keep relative includes resolvable via -I source directory.
    for old,new in edits:s=replace(s,old,new)
    src=out/(module+'.cpp');src.write_text('#include "profile.h"\n'+s)
    cmd=['g++','-std=c++17','-O2','-I'+str(d),'-I'+str(base/'sw/runtime/include'),'-I'+str(base/'sw/kernel/include'),'-I'+str(base/'build/sw'),str(src),'-L'+str(rt),'-lvortex','-o',str(target)]
    if shared:cmd[1:1]=['-shared','-fPIC']
    subprocess.run(cmd,check=True)

def ensure_link(link,target):
    if not target.exists(): raise FileNotFoundError(target)
    if link.exists() or link.is_symlink():
        if link.resolve()!=target.resolve(): raise RuntimeError(f'Stale asset {link}; use a new profile output directory')
    else: link.symlink_to(target,target_is_directory=target.is_dir())

def prepare():
    subprocess.run(['g++','-std=c++17','-O2','-I'+str(base/'sw/runtime/include'),'-I'+str(base/'sw/kernel/include'),'-I'+str(base/'build/sw'),str(repo/'aerial-ldpc/full/full_host.cpp'),'-L'+str(rt),'-lvortex','-o',str(out/'full_host_profile')],check=True)
    # A standalone symbol invocation profiles only the five synchronous stages,
    # not the subsequent resident/asynchronous pipeline check.
    compile_host('aerial-pusch-symbol',[(
        'auto c0=mpm(dev,cores);auto start=Clock::now();wait_release(s[i].launch(q));auto end=Clock::now();auto c1=mpm(dev,cores);',
        'auto c0=mpm(dev,cores);diagnostic::Scope probe(dev,names[i]);auto start=Clock::now();wait_release(s[i].launch(q));auto end=Clock::now();probe.done();auto c1=mpm(dev,cores);')],out/'symbol_host')
    compile_host('aerial-pusch-decoder',[('std::string(std::getenv("HOME")) + "/vortex-aerial-symbol-20261125"','std::string(std::getenv("VORTEX_SYMBOL_DATA"))'),(
        'auto a0=count(d,cores);fk.run(q);auto a1=count(d,cores);',
        'auto a0=count(d,cores);diagnostic::Scope probe(d,namesf[i]);fk.run(q);probe.done();auto a1=count(d,cores);'),(
        'auto c0=count(d,cores);auto start=Clock::now();s[i].run(q);auto end=Clock::now();auto c1=count(d,cores);',
        'auto c0=count(d,cores);diagnostic::Scope probe(d,names[i]);auto start=Clock::now();s[i].run(q);auto end=Clock::now();probe.done();auto c1=count(d,cores);')],out/'decoder_host')
    for module,data,lib,key in [('aerial-vortex-measurement',measurement_data,'libmeasurement_vortex.so','meas'),('aerial-vortex-fft',fft_data,'libfft_vortex.so','fft')]:
        dest=out/key;dest.mkdir(exist_ok=True)
        assets=dest/'assets'
        ensure_link(assets,data/'assets')
        if key=='meas':
            ref=dest/'liboai_reference.so'
            if (data/'liboai_reference.so').exists():ensure_link(ref,data/'liboai_reference.so')
        compile_host(module,[('auto x=count();s[stage].run(c,a,n,nt,m);auto y=count();',
            'auto x=count();std::string label="'+key+'_stage"+std::to_string(stage);diagnostic::Scope probe(c.d,label.c_str());s[stage].run(c,a,n,nt,m);probe.done();auto y=count();')],dest/lib,True)

def run(label,cmd,extra=None):
    env=os.environ.copy();env.update(LD_LIBRARY_PATH=str(rt)+':'+str(tools/'llvm-vortex/lib'),VORTEX_DRIVER='simx',VORTEX_PROFILING='0',PYTHONDONTWRITEBYTECODE='1',VORTEX_SYMBOL_DATA=str(sym),AERIAL_SDK=str(sdk))
    for key in ('AERIAL_PHY_PROFILE','AERIAL_FULL_PROFILE'):env.pop(key,None)
    if extra:env.update(extra)
    f=logs/(label+'.log');print('START',label,flush=True)
    with f.open('w') as fd:
        p=subprocess.run(['timeout','600s','stdbuf','-oL','-eL',*map(str,cmd)],stdout=fd,stderr=subprocess.STDOUT,env=env)
    print('END',label,p.returncode,flush=True)
    if p.returncode: print(f.read_text()[-2500:],flush=True);raise RuntimeError(label)

def tests(which):
    cases={
      'symbol':([out/'symbol_host',sym,'seed20261022',2,4,32,1,128],{}),
      'llr':([out/'symbol_host',out/'llr','seed20261022',2,4,32,1,128],{}),
      'decoder':([out/'decoder_host',dec,'link50',2,4,32,128,'-','parallel'],{}),
      'estimation':([out/'decoder_host',dec,'link50-front-selective',2,4,32,128,'frontend:'+str(front),'parallel'],{}),
      'measurement':(['python3','-u',str(repo/'aerial-vortex-measurement/test_measurement.py'),'--quick','--aerial-only'],{'VORTEX_MEAS_ROOT':str(out/'meas'),'PYTHONPATH':':'.join(map(str,[repo/'aerial-vortex-measurement',repo/'aerial-reference',deps]))}),
      'fft':(['python3','-u',str(P(__file__).with_name('test_fft_original.py'))],{'VORTEX_FFT_ROOT':str(out/'fft'),'PYTHONPATH':':'.join(map(str,[repo/'aerial-vortex-fft',repo/'aerial-reference',deps]))})
    }
    for case in which:
        cmd,e=cases[case]
        for kind in ['base','detail-1','detail-2','detail-3']:
            run(case+'-'+kind,cmd,{**e,**({'AERIAL_PHY_PROFILE':'1'} if kind!='base' else {})})

def prepare_llr():
    sys.path.insert(0,str(deps))
    import numpy as np
    src=repo/'aerial-pusch-symbol'; original=sym; d=out/'llr';d.mkdir(exist_ok=True)
    for n in ['stage0.vxbin','stage1.vxbin','stage3.vxbin','stage4.vxbin','gold_lut.bin']:
        ensure_link(d/n,original/n)
    seed='seed20261022'; f=d/seed;f.mkdir(exist_ok=True);g=original/seed
    for p in g.iterdir():
        if p.name!='rx.bin':ensure_link(f/p.name,p)
    # Independently produce the equalized FP16 input, applying exactly the
    # documented FP32 fused multiplication and FP16 boundary from prepare.py.
    rx=np.fromfile(g/'rx.bin',dtype=np.float16).reshape(14,1272,2)
    coef=np.fromfile(g/'coef_strict.bin',dtype=np.float32).reshape(600,3)
    r,q=rx[:13,:600,0].astype(np.float32),rx[:13,:600,1].astype(np.float32)
    cr,ci=coef[:,0],coef[:,1]
    zr=(r.astype(np.float64)*cr.astype(np.float64)+(-ci*q).astype(np.float64)).astype(np.float32)
    zi=(q.astype(np.float64)*cr.astype(np.float64)+(ci*r).astype(np.float64)).astype(np.float32)
    rx[:13,:600,0]=zr.astype(np.float16);rx[:13,:600,1]=zi.astype(np.float16)
    rx.tofile(f/'rx.bin')
    k=(src/'kernel.cpp').read_text()
    k=replace(k,'float zr=__builtin_fmaf(c[0],yr,-c[1]*yi);\n    float zi=__builtin_fmaf(c[0],yi,c[1]*yr);\n    // Match Aerial LLR_16QAM<float,__half> exactly at half-rounding points.\n    float x=round_half(zr),y=round_half(zi);','// Already equalized FP16 input: identical demapping and output layout.\n    float x=yr,y=yi;')
    (d/'llr_kernel.cpp').write_text(k)
    # Match the existing symbol-2 kernel build and fixed startup address.
    clang=str(tools/'llvm-vortex/bin/clang++'); build=base/'build'
    flags=[clang,'--target=riscv32-unknown-elf','--sysroot='+str(tools/'riscv32-gnu-toolchain/riscv32-unknown-elf'),'--gcc-toolchain='+str(tools/'riscv32-gnu-toolchain'),'-Xclang','-target-feature','-Xclang','+xvortex','-Xclang','-target-feature','-Xclang','+zicond','-mllvm','-disable-loop-idiom-all','-march=rv32imaf','-mabi=ilp32f','-O3','-mcmodel=medany','-fno-rtti','-fno-exceptions','-ffp-contract=off','-nostartfiles','-nostdlib','-fdata-sections','-ffunction-sections','-D__VORTEX__','-DNDEBUG','-DVX_CFG_XLEN=32','-DVX_CFG_XLEN_32','-I'+str(base/'sw/kernel/include'),'-I'+str(build/'sw'),'-I'+str(build/'hw'),'-I'+str(base/'sw/common'),'-I'+str(src)]
    links=['-Wl,-Bstatic,--gc-sections,-T,'+str(base/'sw/kernel/scripts/link32.ld')+',--defsym=STARTUP_ADDR=0x81020000',str(build/'sw/kernel/libvortex2.a'),'-L'+str(tools/'libc32/lib'),'-lm','-lc',str(tools/'libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a')]
    def call(q):subprocess.run(q,cwd=d,check=True)
    call(flags+['-DSYMBOL_STAGE=2','-c','llr_kernel.cpp','-o','llr.o'])
    call(flags+['-DNEED_GP','-DNEED_TLS','-DNEED_INITFINI','-DKMU_ENABLE','-c',str(base/'sw/kernel/src/vx_start.S'),'-o','start.o'])
    call(flags+['start.o','llr.o']+links+['-o','pre.elf'])
    start=subprocess.check_output(['bash',str(base/'sw/kernel/scripts/kernel_startup.sh'),str(tools/'llvm-vortex/bin/llvm-objdump'),'pre.elf'],cwd=d,text=True).split()
    call(flags+start+['-DKMU_ENABLE','-c',str(base/'sw/kernel/src/vx_start.S'),'-o','start.o'])
    call(flags+['start.o','llr.o']+links+['-o','llr.elf'])
    subprocess.run(['python3',str(base/'sw/kernel/scripts/vxbin.py'),'llr.elf','stage2.vxbin'],cwd=d,env={**os.environ,'OBJCOPY':str(tools/'llvm-vortex/bin/llvm-objcopy')},check=True)

if __name__=='__main__':
    if len(sys.argv)<2 or sys.argv[1] in ('-h','--help'):
        print('Usage: profile_hosts.py prepare | prepare-llr | symbol llr decoder estimation measurement fft')
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='prepare-llr':prepare_llr()
    else:tests(sys.argv[1:])
