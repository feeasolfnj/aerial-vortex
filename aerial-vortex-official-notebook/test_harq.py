"""Verify RV0..3 resource mapping and device HARQ memory versus an independent
uncompressed circular buffer reference. No CUDA runtime or file output fallback.
"""
import ctypes as C
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import notebook_backend as b

def reference_recover(llr,rv):
    p=b.PROFILE;z,n,cb,kp,k,q,re=[p[t] for t in ('Z','N','CB','KP','K','QM','RE')]
    start=((0,17,33,56) if p['BG']==1 else (0,13,25,43))[rv]*z
    pos=(np.arange((n-2)*z)+start)%((n-2)*z)+2*z
    pos=pos[(pos<kp)|(pos>=k)];out=np.zeros((cb,n*z),np.float32);offset=0
    for i in range(cb):
        e=q*(re//cb+(i>=cb-re%cb));raw=llr[offset:offset+e].reshape(-1,q).T.ravel();offset+=e
        np.add.at(out[i],pos[np.arange(e)%len(pos)],raw)
    assert offset==len(llr);return out

def main():
    p=b.PROFILE;u=SimpleNamespace(rnti=1234,data_scid=0,dmrs_scrm_id=41,scid=0)
    payload=np.fromfile(b.ASSETS/'reference-payload.bin',np.uint8);refcode=np.fromfile(b.ASSETS/'reference-code.bin',dtype='<u4')
    r=b.Radio();rng=np.random.default_rng(2026112509);records=[];iqs={};previous=None;initial=None
    try:
        for rv in range(4):
            g=r.tx(0,u,payload,rv=rv);code=np.empty_like(refcode);b.check(b._lib.vf_tx_code(r.h,b.ptr(code)))
            want=b.complex_grid(np.fromfile(b.ASSETS/('reference-grid.bin' if rv==0 else f'reference-grid-rv{rv}.bin'),dtype='<f4').reshape(14,3276,2))
            assert np.array_equal(code,refcode) and np.array_equal(g,want),f'RV{rv} independent TX mismatch'
            raw=np.concatenate((g*np.complex64(.82+.13j),g*np.complex64(.7-.23j)),axis=2)
            noise=(rng.normal(0,.23,raw.shape)+1j*rng.normal(0,.23,raw.shape)).astype(np.complex64);iqs[rv]=raw+noise
            print('HARQ_TX',rv,'code_and_grid_exact',r.tx_cycles,flush=True)
        try:r.rx(0,u,41,iqs[0],rv=0,ndi=0)
        except RuntimeError:pass
        else:raise AssertionError('uninitialized retransmission accepted')
        for step,rv in enumerate((0,2,3,1,0)):
            ndi=int(step in (0,4));crc,ps=r.rx(0,u,41,iqs[rv],rv=rv,ndi=ndi)
            llr=np.empty(p['G'],np.float32);b.check(b._lib.vf_rx_llr(r.h,b.ptr(llr)))
            expected=reference_recover(llr,rv)
            if not ndi:expected+=previous
            expected=np.clip(expected,-128,128);expected[:,p['KP']:p['K']]=64
            soft=np.empty_like(expected);b.check(b._lib.vf_rx_soft(r.h,0,b.ptr(soft)))
            err=float(np.max(np.abs(soft-expected)));np.testing.assert_allclose(soft,expected,rtol=2e-6,atol=2e-5)
            if step==0:initial=soft.copy()
            if step==4:np.testing.assert_allclose(soft,initial,rtol=2e-6,atol=2e-5)
            previous=soft.copy();pe=int(np.count_nonzero(ps[0]!=payload));row=dict(step=step,rv=rv,ndi=ndi,crc=int(crc[0]),payload_error_bytes=pe,soft_max_error=err,nonzero_positions=int(np.count_nonzero(soft)),unsaturated_nonzero=int(np.count_nonzero((soft!=0)&(np.abs(soft)<128))))
            records.append(row);print('HARQ_RX '+json.dumps(row),flush=True)
        assert records[3]['crc']==0 and records[3]['payload_error_bytes']==0,'combined TB failed'
        # Same RV0 and exact input after reset must recover identical soft information.
        assert records[4]['nonzero_positions']==records[0]['nonzero_positions']
        other=np.empty_like(previous)
        assert b._lib.vf_rx_soft(r.h,1,b.ptr(other))!=0,'uninitialized second bank readable'
        libs=Path('/proc/self/maps').read_text();assert 'libcuda.so' not in libs and 'libcudart.so' not in libs and 'libvortex' in libs
        (b.ROOT/'harq-simx.json').write_text(json.dumps(dict(status='passed',profile=p,tx_rv=[0,1,2,3],rows=records,reference='independent uncompressed circular positions, filler skipping, inverse interleaving, additive soft state'),indent=2)+'\n')
        print('VORTEX_HARQ_PASSED!',flush=True)
    finally:r.close()
if __name__=='__main__':main()
