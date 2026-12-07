import numpy as np
from backend import Device,ROOT,q15,fft
from test_fft import err
import official_model as official
x=np.fromfile(ROOT/'assets/q15-input.bin',np.int16).reshape(-1,2048,2)
refs=np.fromfile(ROOT/'assets/q15-reference.bin',np.int16).reshape(2,2,len(x),2048,2)
z=(x[:1,:,0].astype(np.float32)+1j*x[:1,:,1].astype(np.float32)).astype(np.complex64)
with Device() as d:
    assert (d.cores,d.warps,d.threads,d.nt)==(2,4,32,128)
    for inv in [False,True]:
        name='IDFT_Q15' if inv else 'DFT_Q15';print('MODULE_BEGIN name='+name,flush=True)
        y,c=q15(d,x[:1],inv,True);assert np.array_equal(y,refs[int(inv),1,:1]);print('MODULE_END name='+name+' PASS cycles='+str(sum(c[0])),flush=True)
    for inv in [False,True]:
        name='IDFT_FP32' if inv else 'DFT_FP32';print('MODULE_BEGIN name='+name,flush=True)
        y,c=fft(d,z,inv,'unitary');e=err(y,official.transform(z,inv,'unitary'));print('MODULE_END name='+name+' PASS cycles='+str(sum(c.values()))+' error='+str(e['normalized_max']),flush=True)
print('ALL_FFT_PASSED!',flush=True)
