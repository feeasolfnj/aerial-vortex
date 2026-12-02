#!/usr/bin/env python3
"""Extract original Aerial PUCCH tables, generate IFFT constant twiddles."""
import sys,ast,re,hashlib,json,os
from pathlib import Path
import numpy as np

def table(s,name):
    m=re.search(r'\b'+name+r'\s*\[[^;=]+?\]\s*=\s*(\{.*?\});',s,re.S);assert m,name
    v=np.array(ast.literal_eval(m[1].replace('{','[').replace('}',']')),np.float32)
    return (v[...,0].astype(np.float16).astype(np.float32)+1j*v[...,1].astype(np.float16).astype(np.float32)).astype('<c8')

def initializer(s,name):
    m=re.search(r'\b'+name+r'\s*\[[^;=]*?\]\s*=\s*(\{.*?\});',s,re.S);assert m,name
    raw=re.sub(r'/\*.*?\*/|//[^\n]*','',m[1],flags=re.S)
    return ast.literal_eval(raw.replace('{','[').replace('}',']'))

def main():
    sdk,out=map(Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
    p=sdk/'cuPHY/src/cuphy/pucch_F0_receiver/pucch_F0_receiver.cu';s=p.read_text();base=table(s,'rBase');phase=table(s,'csPhaseRamp');assert base.shape==(30,12) and phase.shape==(12,12)
    base.tofile(out/'pucch0_base.bin');phase.tofile(out/'pucch0_phase.bin')
    for n in (256,1024):np.exp(2j*np.pi*np.arange(n//2)/n).astype('<c8').tofile(out/f'ifft{n}.bin')
    polar=sdk/'cuPHY/src/cuphy/comp_cwTreeTypes/comp_cwTreeTypes.cu';src=polar.read_text()
    rel={};wm={}
    for n in (32,64,128,256,512,1024):
        rel[n]=initializer(src,f'POLAR_REL_SEQ_IDXS_{n}');wm[n]=initializer(src,f'POLAR_WM_ARRAY_{n}')
        assert sorted(rel[n])==list(range(n)) and len(wm[n])==n and all(w==2**i.bit_count() for i,w in enumerate(wm[n]))
    pe=sdk/'cuPHY/src/cuphy/polar_encoder/polar_encoder.cu';it=initializer(pe.read_text(),'POLAR_ENC_INFO_BIT_INTERLEAVER_IDX');assert sorted(it)==list(range(164))
    d=dict(rel=rel,wm=wm,forward=initializer(src,'POLAR_REL_SEQ_FORBID_IDXS_FWD'),backward=initializer(src,'POLAR_REL_SEQ_FORBID_IDXS_BWD'),dl_interleave=it)
    (out/'polar_tables.json').write_text(json.dumps(d)+'\n')
    f1=sdk/'cuPHY/src/cuphy/pucch_F1_receiver/pucch_F1_receiver.cu';s1=f1.read_text()
    for name,shape in [('rBase',(30,12)),('csPhaseRamp',(12,12)),('s',(12,))]+[(f'tOCC_{k}',(k,k)) for k in range(2,8)]:
        a=table(s1,name);assert a.shape==shape;(out/f'f1_{name}.bin').write_bytes(a.tobytes())
    wt=['Wt1_2_2','Wt_3_2','Wt1_3_3','Wt_4_3','Wt_4_4','Wt_5_4','Wt_5_5','Wt_6_5','Wt_6_6','Wt_7_6','Wt_7_7']
    for name,shape in [('Wf',(12,12)),('W_noiseIso',(8,12))]+[(n,((k+1)//2,k//2)) for k,n in enumerate(wt,4)]:
        a=np.asarray(initializer(s1,name),np.float16).astype('<f4');assert a.shape==shape;(out/f'f1_{name}.bin').write_bytes(a.tobytes())
    ss=sdk/'cuPHY/src/cuphy/ss/ss.cu';s2=ss.read_text();pss=initializer(s2,'SSB_PSS_X_EXT')[:127];sss0=initializer(s2,'SSB_SSS_X0');sss1=initializer(s2,'SSB_SSS_X1');assert len(pss)==len(sss0)==len(sss1)==127
    np.asarray(pss+sss0+sss1,np.uint8).tofile(out/'ss_sequences.bin')
    gold_path=Path(os.environ.get('AERIAL_GOLD_LUT',str(Path.home() / 'vortex-official-notebook-20261125/profiles/rb273-mcs2/assets/gold_lut.bin')))
    gold=gold_path.read_bytes();assert len(gold)>=216*8;(out/'gold_lut.bin').write_bytes(gold)
    f2=sdk/'cuPHY/src/cuphy/pucch_F2_front_end/pucch_F2_front_end.cu';s3=f2.read_text()
    for k in range(1,5):
        x=table(s3,f'W{k}');assert x.shape==(12*k,4*k);x.tofile(out/f'f2_W{k}.bin')
    rm=sdk/'cuPHY/src/cuphy/pucch_receiver/rm_codebook.h';s4=rm.read_text();a=np.array(initializer(s4,'rm_codebook_0'),np.float32).reshape(2048,32);assert set(np.unique(a))=={-1.,1.}
    packed=np.packbits((a<0).astype(np.uint8),axis=1,bitorder='big').copy().view('>u4').astype('<u4').ravel();packed.tofile(out/'rm_codebook.bin')
    f3=sdk/'cuPHY/src/cuphy/pucch_F3_front_end/pucch_F3_front_end.cu';s5=f3.read_text()
    for k in range(1,5):
        x=table(s5,f'W{k}');assert x.shape==(12*k,12*k);x.tofile(out/f'f3_W{k}.bin')
    patterns={}
    for k in range(4,15):
        for suffix in ('','_add') if k>=10 else ('',):
            name=str(k)+suffix;d=initializer(s5,'SetSymDmrs_'+name);t=initializer(s5,'SetSymData_'+name);assert sorted(d+t)==list(range(k));patterns[name]={'dmrs':d,'data':t}
    (out/'f3_patterns.json').write_text(json.dumps(patterns)+'\n')
    sr=sdk/'cuPHY/src/cuphy/srstx/srstx_tf_signal.cu';st=sr.read_text()
    for n in (12,24):
        x=np.asarray(initializer(st,f'd_phi_{n}'),np.int8);assert x.shape==(30,n);x.tofile(out/f'f3_phi{n}.bin')
    (out/'manifest.json').write_text(json.dumps(dict(pucch_f0_source=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),ifft='positive angle, no normalization',polar_source=str(polar),polar_sha256=hashlib.sha256(polar.read_bytes()).hexdigest(),pucch_f1_sha256=hashlib.sha256(f1.read_bytes()).hexdigest()),indent=2)+'\n')
    print('Aerial PUCCH0 rBase and csPhaseRamp tables verified.')
if __name__=='__main__':main()
