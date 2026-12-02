#!/usr/bin/env python3
"""Generate independent 5G BG1 references; no CUDA device or Vortex is used."""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

ldpc=load_module('ldpc_ref',HERE.parent/'aerial-ldpc'/'generate_vectors.py')
symbol=load_module('symbol_ref',HERE.parent/'aerial-pusch-symbol'/'prepare.py')

def graph(path,z):
    text=path.read_text()
    def array(name):
        return ldpc.ints(re.search(r'\b'+name+r'\[[^\]]+\]\s*=\s*\{(.*?)\};',text,re.S)[1])
    rows=array('bg1_csr_row_array');cols=array('bg1_csr_col_array')
    match=re.search(r'\{\s*/\*\s*iLS = \d+, Z = '+str(z)+r'\s*\*/(.*?)\}',text,re.S)
    assert match is not None,z
    shifts=ldpc.ints(match[1]);assert len(rows)==47 and rows[-1]==len(cols)==len(shifts)==316
    edges=[list(zip(cols[rows[r]:rows[r+1]],shifts[rows[r]:rows[r+1]])) for r in range(46)]
    assert all(len({c for c,s in ee})==len(ee) and all(0<=s<z for c,s in ee) for ee in edges)
    return np.array(rows+cols+shifts,dtype='<u4'),edges

def crc(bits,poly):
    r=0
    for b in bits:
        r=((r<<1)&0xffffff)^(poly if ((r>>23)^int(b))&1 else 0)
    return r

def append_crc(bits,pol):
    r=crc(bits,pol)
    out=np.concatenate((bits,np.array([(r>>(23-j))&1 for j in range(24)],dtype=np.uint8)))
    assert crc(out,pol)==0
    return out

def encode(z,edges,cb):
    ldpc.Z=z;ldpc.W=z//32
    cols=[[sum(int(b)<<i for i,b in enumerate(c[j*z:(j+1)*z])) for j in range(22)] for c in cb]
    code=ldpc.references(edges,cols)
    return np.array([[((col>>t)&1) for col in x for t in range(z)] for x in code],dtype=np.uint8)

def rm(c,z,kprime,e,qm):
    # Full graph -> punctured systematic/parity sequence, skip filler -> RV0 -> interleave.
    x=np.concatenate((c[:,2*z:kprime],c[:,22*z:]),axis=1)
    selected=np.take(x,np.arange(e)%x.shape[1],axis=1)
    return selected.reshape(2,qm,e//qm).transpose(0,2,1).reshape(-1)

def recover(llr,z,kprime,e,qm,scale):
    original=llr.reshape(2,e//qm,qm).transpose(0,2,1).reshape(2,e)
    src=(original*np.float32(scale)).astype(np.float32)
    nb=68*z;k=22*z;idx=np.r_[np.arange(2*z,kprime),np.arange(k,nb)]
    app=np.zeros((2,nb),np.float32)
    for r in range(2):
        for p,x in enumerate(src[r]):app[r,idx[p%len(idx)]]+=x
    app=np.clip(app,-32,32);app[:,kprime:k]=64
    return app

def fixture(out,name,z,a,kprime,e,qm,scale,table,payload,c,final,llr,badcrc=False,note=''):
    p=out/name;p.mkdir(exist_ok=True)
    llr=np.asarray(llr,dtype='<f4');assert llr.shape==(2*e,) and np.all(np.isfinite(llr))
    harderr=int(np.count_nonzero((llr<0)!=final))
    cbcrc=[crc(x[:kprime],0x800063) for x in c];tb=np.concatenate([x[:kprime-24] for x in c])
    tbcrc=crc(tb,0x864cfb)
    assert cbcrc==[0,0] and (tbcrc!=0)==badcrc
    assert np.array_equal(np.packbits(tb[:a],bitorder='big'),payload)
    values={'table':table,'payload':payload,'hard':c.astype(np.uint8),'llr':llr,'rate':recover(llr,z,kprime,e,qm,scale).astype('<f4')}
    for k,v in values.items():np.asarray(v).tofile(p/(k+'.bin'))
    (p/'profile.txt').write_text(f'{z} {a} {kprime} {e} {qm} 12 {scale:.10g} {int(badcrc)} {tbcrc}\n')
    info=dict(name=name,z=z,bg=1,a=a,cb=2,k=22*z,kprime=kprime,filler=22*z-kprime,e=e,g=2*e,qm=qm,rv=0,llr_scale=scale,
              max_iterations=12,input_hard_errors=harderr,expected_tb_crc=tbcrc,expected_cb_crc=cbcrc,note=note)
    (p/'fixture.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info),flush=True)
    return p

def main():
    hfile,table_path,out,symroot=map(Path,sys.argv[1:5]);out.mkdir(parents=True,exist_ok=True)
    symroot.mkdir(parents=True,exist_ok=True)
    # Previously cross-checked Aerial Zc224 MCS9 TB. Verify the complete graph independently.
    table,edges=graph(table_path,224)
    with h5py.File(hfile,'r') as f:
        cb=np.asarray(f['TbCbsUncoded'][:],dtype=np.uint8)
        payload=np.asarray(f['TbPayloadBytes'][:],dtype=np.uint8).reshape(-1)
        final=np.asarray(f['FinalCodedBits'][:],dtype=np.uint8).reshape(-1)
        ref=np.asarray(f['TbCbsCoded'][:],dtype=np.uint8)
    c=np.concatenate((cb[:,:448],ref),axis=1)
    assert np.array_equal(c,encode(224,edges,cb));assert np.array_equal(final,rm(c,224,4776,7200,2))
    fixture(out,'z224',224,9480,4776,7200,2,1.0,table,payload,c,final,(1-2*final.astype(np.float32))*8,
            note='Actual historic Aerial-cross-checked PDSCH MCS9 reference, ideal LLR')

    # 50RB x 13 symbols minus 3*300 DMRS RE = 6900 RE * 4 bits. MCS14/table0 R=553/1024.
    # TBS quantization: round((27600*553/1024-24)/256)*256=14848, C=2,
    # TBS=16*ceil((14848+24)/16)-24=14856. BG1 lifting Z=352, K'=7464.
    z,a,kprime,e,qm=352,14856,7464,13800,4
    table,edges=graph(table_path,z)
    rng=np.random.default_rng(20261125)
    payload=rng.integers(0,256,a//8,dtype=np.uint8)
    tb=append_crc(np.unpackbits(payload,bitorder='big'),0x864cfb)
    badtb=tb.copy();badtb[-1]^=1
    cbs=[]
    for x in (tb,badtb):
        for block in x.reshape(2,-1):
            cbs.append(np.pad(append_crc(block,0x800063),(0,22*z-kprime)))
    codes=encode(z,edges,np.array(cbs,np.uint8));c=codes[:2];badc=codes[2:]
    final=rm(c,z,kprime,e,qm);badfinal=rm(badc,z,kprime,e,qm)
    # Generate a legal 16-QAM frequency-domain input matching the existing receiver fixture.
    scrambled=(final^symbol.gold_reference(symbol.CINIT,2*e)).reshape(-1,4).astype(np.float32)
    i=(1-2*scrambled[:,0])*(1+2*scrambled[:,2])/np.sqrt(10.)
    q=(1-2*scrambled[:,1])*(1+2*scrambled[:,3])/np.sqrt(10.)
    s=i+1j*q
    h=np.column_stack((rng.uniform(.55,1.,600),rng.uniform(-.3,.3,600))).astype(np.float16).astype(np.float32)
    valid=np.ones((13,600),dtype=bool);valid[[0,5,10],::2]=False
    grid=np.zeros((13,600),dtype=np.complex64);grid[valid]=s
    # Input pilot locations are not consumed by the current symbol-processing path.
    grid[~valid]=(1+1j)/np.sqrt(2.)
    y=grid*(h[:,0]+1j*h[:,1]);rx=np.zeros((14,1272,2),np.float16)
    rx[:13,:600,0]=y.real;rx[:13,:600,1]=y.imag
    symbol.emit(symroot,'link50',rx,h)
    llr=np.fromfile(symroot/'link50'/'final_strict.bin',dtype='<f4')
    assert np.array_equal((llr<0).astype(np.uint8),final)
    fixture(out,'link50',z,a,kprime,e,qm,1/512,table,payload,c,final,llr,
            note='Synthetic legal 50RB MCS14 16QAM frequency-domain IQ; exact symbol chain reference; no noise')
    # Nonzero hard-decision errors with reasonable weak confidence, to test recovery.
    weak=llr.copy();bad=np.r_[np.arange(101,140,4),e+np.arange(201,240,4)]
    weak[bad]=np.where(final[bad]!=0,48.,-48.)
    fixture(out,'link50-errors',z,a,kprime,e,qm,1/512,table,payload,c,final,weak,
            note='Twenty deliberately flipped low-confidence coded-bit LLRs; tests error correction')
    # An additional nontrivial soft-input test exercises multiple LDPC sweeps.
    # This is a synthetic coded-bit BPSK/AWGN test, separate from the 16QAM IQ link.
    nrng=np.random.default_rng(2026112502)
    snr=2.5;var=1/(2*10**(snr/10))
    y=(1-2*final.astype(np.float64))+nrng.normal(0,np.sqrt(var),final.size)
    noisy=(2*y/var).astype(np.float32)
    fixture(out,'link50-noisy',z,a,kprime,e,qm,1.0,table,payload,c,final,noisy,
            note='Synthetic coded-bit BPSK/AWGN, Es/N0=2.5 dB, deterministic seed 2026112502')
    fixture(out,'link50-badcrc',z,a,kprime,e,qm,1,table,payload,badc,badfinal,(1-2*badfinal.astype(np.float32))*8,
            badcrc=True,note='Valid LDPC and CB CRC, deliberately wrong TB CRC: receiver must reject')
    (out/'manifest.json').write_text(json.dumps(dict(table_path=str(table_path),table_sha256=hashlib.sha256(table_path.read_bytes()).hexdigest(),
        verified_z224_source=str(hfile),z224_sha256=hashlib.sha256(hfile.read_bytes()).hexdigest(),
        z352_reference='Independent GF(2) elimination and full syndrome; exact Aerial BG1 table; synthetic test vectors'),indent=2)+'\n')

if __name__=='__main__':main()
