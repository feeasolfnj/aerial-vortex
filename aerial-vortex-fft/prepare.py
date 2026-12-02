#!/usr/bin/env python3
"""Prepare deterministic exact benchmark vectors and SHA provenance."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def xorshift(seed,count=4096):
    x=seed or 1;v=[]
    for _ in range(count):
        x^=(x<<13)&0xffffffff;x^=x>>17;x^=(x<<5)&0xffffffff;v.append(x)
    return np.array(v,np.uint32)
def main():
    out,oai,benchmark,sdk=map(Path,sys.argv[1:5]);out.mkdir(parents=True,exist_ok=True)
    cases=[];names=[]
    for seed in (20261022,42,0):names.append(f'bench-seed{seed}');cases.append(((xorshift(seed)%729).astype(np.int32)-364).astype(np.int16))
    names.extend(['zero','impulse','alternating-extrema','wide-random','constant','ramp'])
    cases.append(np.zeros(4096,np.int16));imp=np.zeros(4096,np.int16);imp[2*177]=32767;imp[2*177+1]=-32768;cases.append(imp)
    cases.append(np.resize(np.array([-32768,32767,32767,-32768],np.int16),4096));cases.append((xorshift(20261126)&65535).astype(np.uint16).view(np.int16));cases.append(np.full(4096,12345,np.int16));cases.append(np.arange(-2048,2048,dtype=np.int16))
    np.array(cases,dtype='<i2').reshape(-1,2048,2).tofile(out/'q15-input.bin')
    rev=np.array([int(f'{i:011b}'[::-1],2) for i in range(2048)],dtype='<u4');rev.tofile(out/'q15-rev.bin')
    files=[oai/'oai_dfts_rvv.h',oai/'oai_dfts.c',benchmark/'src/bench.c',benchmark/'src/parallel_fft.c',sdk/'cuPHY/src/cuphy/prach_receiver/prach_receiver.cu',sdk/'cuPHY/src/cuphy/channel_eq/channel_eq.cu',sdk/'cuPHY/src/cuphy/channel_eq/dft_s_ofdm_bluestein_workspace.hpp']
    (out/'manifest.json').write_text(json.dumps(dict(cases=names,case_count=len(names),fixed_reference='Original XSAI RVV function oai_rvv_fft2048_packed_i32 compiled and run in QEMU VLEN256; twiddle generated through identical init_rad2 formula.',float_reference='NumPy complex128 FFT and IFFT; unnormalized cuFFTDx direction or explicit mathematical scaling; no Nvidia runtime',source_sha256={str(p):sha(p) for p in files}),indent=2)+'\n')
if __name__=='__main__':main()
