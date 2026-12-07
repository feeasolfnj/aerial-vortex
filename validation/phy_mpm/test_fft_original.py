import numpy as np
from backend import Device,ROOT,q15,bluestein
import official_model as official
from test_fft import err
import json

x=np.fromfile(ROOT/'assets/q15-input.bin',np.int16).reshape(-1,2048,2)
ref=np.fromfile(ROOT/'assets/q15-reference.bin',np.int16).reshape(2,2,len(x),2048,2)
z=(np.random.default_rng(20261126).standard_normal((1,600))+1j*np.random.default_rng(20261127).standard_normal((1,600))).astype(np.complex64)
with Device() as d:
    assert (d.cores,d.warps,d.threads,d.nt)==(2,4,32,128)
    for inv in [False,True]:
        name='IDFT' if inv else 'DFT'
        print('MODULE_BEGIN name='+name,flush=True)
        y,cy=q15(d,x[:1],inv,True,repeat=1)
        assert np.array_equal(y,ref[int(inv),1,:1]);print('MODULE_END name='+name+' PASS cycles='+str(sum(cy[0])),flush=True)
    for inv in [False,True]:
        name='Aerial_IDFT' if inv else 'Aerial_DFT'
        print('MODULE_BEGIN name='+name,flush=True)
        y,cy=bluestein(d,z,inv,'unitary');e=err(y,official.transform(z,inv,'unitary',use_bluestein=True));print('MODULE_END name='+name+' PASS details='+json.dumps(cy,separators=(',',':'))+' error='+str(e['normalized_max']),flush=True)
print('ALL_FFT_PASSED!',flush=True)
