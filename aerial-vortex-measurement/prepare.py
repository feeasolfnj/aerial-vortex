#!/usr/bin/env python3
"""Extract the original OAI integer dB table and x86 oracle functions.

The oracle uses the original SSE/AVX operation sequence (SIMDe intrinsic
names replaced by matching native x86 intrinsics), not the Vortex code.
"""
import hashlib,json,re,sys
from pathlib import Path
import numpy as np

def function(text,rx):
    m=re.search(rx,text);assert m,rx
    start=m.start();i=text.index('{',m.end()-1);level=1;j=i+1
    while level:
        if text[j]=='{':level+=1
        elif text[j]=='}':level-=1
        j+=1
    return text[start:j]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    oai,bench,sdk,out=map(Path,sys.argv[1:5]);out.mkdir(parents=True,exist_ok=True)
    s=oai/'openair1/PHY/TOOLS/signal_energy.c';d=oai/'openair1/PHY/TOOLS/dB_routines.c';g=oai/'openair1/PHY/NR_ESTIMATION/nr_measurements_gNB.c';b=bench/'src/standalone.c';a=sdk/'cuPHY/src/cuphy/pusch_rssi/pusch_rssi.cu'
    tab=re.search(r'static const int8_t dB_table\[256\]\s*=\s*\{(.*?)\};',d.read_text(),re.S)
    vals=list(map(int,re.findall(r'\d+',tab[1])));assert len(vals)==256
    np.array(vals,dtype='<u4').tofile(out/'db.bin')
    e=function(s.read_text(),r'uint32_t signal_energy_nodc\([^)]*\)\s*\{')
    av=function(b.read_text(),r'static uint32_t average_u32\([^)]*\)\s*\{')
    db=function(d.read_text(),r'int8_t dB_fixed\(uint32_t x\)\s*\{');ratio=function(d.read_text(),r'int8_t dB_fixed2\([^)]*\)\s*\{')
    original='\n'.join([e,av,db,ratio]).replace('simde__m','__m').replace('simde_mm','_mm')
    pre='''// Generated reference from OAI Public License 1.1 sources. See manifest.json.\n#include <stdint.h>\n#include <immintrin.h>\n#include <cstdlib>\n#include <algorithm>\nstruct c16_t{int16_t r,i;};\n#define AssertFatal(c,...) do{if(!(c))abort();}while(0)\n'''
    wrapper='''
extern "C" void oai_reference(const uint32_t* rx0,const uint32_t* ch0,const uint32_t* n0,const uint32_t* prev,const uint32_t* v,float gain,uint32_t* energy,uint32_t* ant,int32_t* res){
  auto rx=reinterpret_cast<const c16_t*>(rx0);auto ch=reinterpret_cast<const c16_t*>(ch0);
  unsigned nr=v[0],nl=v[1],fft=v[2],rb=v[5],f=12*rb,ns=v[7];
  for(unsigned k=0;k<nr*nl;++k)energy[k]=signal_energy_nodc(ch+k*fft,f);
  unsigned start=(v[9]+v[4]*12)%fft;
  for(unsigned r=0;r<nr;++r)for(unsigned s=0;s<ns;++s){auto row=rx+(r*14+v[6]+s)*fft;
    unsigned n=std::min(f,fft-start);uint64_t e=signal_energy_nodc(row+start,n);
    if(n!=f)e=(e*n+uint64_t(signal_energy_nodc(row,f-n))*(f-n))/f;
    energy[nr*nl+r*ns+s]=e;}
  uint32_t tot=0;
  for(unsigned r=0;r<nr;++r){uint32_t h=0;for(unsigned l=0;l<nl;++l){int32_t x=energy[l*nr+r];if(x>0)h+=x;}tot+=h;
    uint64_t re=0;for(unsigned j=0;j<ns;++j)re+=energy[nr*nl+r*ns+j];
    ant[r]=h;ant[nr+r]=re/ns+(v[8]==v[6]?0:prev[r]);ant[2*nr+r]=average_u32(n0+r*v[3]+v[4],rb)+(v[8]==v[6]?0:prev[nr+r]);}
  res[0]=tot;res[1]=dB_fixed(tot);res[2]=int(res[1]+30-90.3089986992-double(gain)-dB_fixed(fft));res[3]=dB_fixed2(tot,v[10]);
}
'''
    (out/'oai_reference.cpp').write_text(pre+tab[0]+';\n'+original+wrapper,encoding='utf-8')
    manifest=dict(source_hashes={str(p):sha(p) for p in (s,d,g,b,a)},reference='OAI SIMD functions compiled to original x86 arithmetic; outer geometry independently expressed. Aerial uses independent NumPy FP64 formulas.',wrap='Physical carrier wrap handled as two weighted regions; the original fixture is contiguous; no claim of reproducing OAI out-of-bound behavior for arbitrary allocation.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
