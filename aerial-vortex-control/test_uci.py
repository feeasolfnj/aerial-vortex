#!/usr/bin/env python3
import os,json
from pathlib import Path
import numpy as np
from backend import Device,ROOT,ASSETS,half
from geometry import gold_reference
from polar import encode_segment
from uci import f2_params,f2_receive,rm_decode,simplex_decode,short_reference_encode


def main():
    rng=np.random.default_rng(202611253);d=Device();rows=[]
    try:
        for k in range(1,12):
            E=96;x=rng.integers(0,2,(4,k),np.uint8);t=np.stack([short_reference_encode(a,E) for a in x]);ll=(1-2*t.astype(np.float32))*5+rng.normal(0,.1,t.shape).astype(np.float32)
            if k<=2:u,_,cy=simplex_decode(d,ll,k)
            else:u,_,metrics,cy=rm_decode(d,ll,k)
            np.testing.assert_array_equal(u,x);rows.append(dict(module='short_UCI',K=k,E=E,cycles=cy))
        print('SHORT UCI: K=1..11 native simplex and RM PASS',flush=True)
        for rb,ns,A in ((1,1,3),(2,2,11),(3,1,2),(4,2,12),(5,2,32),(7,1,25)):
            E=rb*ns*16;x=rng.integers(0,2,(1,A),np.uint8)
            tx=short_reference_encode(x[0],E) if A<12 else encode_segment(d,x,E)[1][0]
            kw=dict(slot=3,start_sym=12,start_rb=5,second_rb=17 if ns==2 else None,dmrs_id=41,rnti=1234,data_id=77);starts,seeds,words=f2_params(ns,rb,**kw)
            F=12*rb;N=4*rb;pil=np.empty((ns,N),np.complex64);grid=np.zeros((ns,F),np.complex64);data=np.asarray(tx)^np.array(gold_reference(seeds[0],E),np.uint8)
            for s in range(ns):
                q=gold_reference(seeds[s+1],8*(starts[s]+rb))[8*starts[s]:];bits=np.array(q,np.float32).reshape(N,2);pil[s]=.70703125*((1-2*bits[:,0])+1j*(1-2*bits[:,1]));grid[s,1::3]=pil[s]
                z=data[s*rb*16:(s+1)*rb*16].astype(np.float32).reshape(rb*8,2);grid[s,np.arange(F)%3!=1]=.70703125*((1-2*z[:,0])+1j*(1-2*z[:,1]))
            h=np.array([.81+.15j,.63-.18j]);iq=grid[:,None,:]*h[None,:,None];iq+=.003*(rng.standard_normal(iq.shape)+1j*rng.standard_normal(iq.shape));r=f2_receive(d,iq,A,L=1,**kw)
            np.testing.assert_array_equal(r['payload'],x);assert not r['dtx'];np.testing.assert_allclose(r['pilots'],pil,atol=0,rtol=0)
            q=half(iq);ls=q[:,:,1::3]*pil[:,None,:].conj();np.testing.assert_allclose(r['ls'],ls,rtol=1e-5,atol=1e-6)
            w=np.fromfile(ASSETS/f'f2_W{min(rb,4)}.bin','<c8').reshape(12*min(rb,4),4*min(rb,4));est=np.empty_like(q)
            starts2=list(range(0,N-15,16)) if rb>=4 else [0]
            if rb>=4 and rb%4:starts2.append(N-16)
            for i in starts2:est[:,:,3*i:3*i+w.shape[0]]=np.einsum('kj,srj->srk',w,ls[:,:,i:i+w.shape[1]])
            np.testing.assert_allclose(r['h'],est,rtol=4e-5,atol=3e-6)
            row=dict(module='PUCCH2',RB=rb,symbols=ns,A=A,E=E,front_cycles=r['cycles'],decode_cycles=r['decoder_cycles'],sinr_db=r['sinr_db']);rows.append(row);print('F2 '+json.dumps(row),flush=True)
        libs=Path('/proc/self/maps').read_text();assert 'libcuda.so' not in libs and 'libcudart.so' not in libs and 'libvortex' in libs
        (ROOT/('uci-'+os.environ.get('VORTEX_DRIVER','simx')+'.json')).write_text(json.dumps(dict(status='passed',rows=rows),indent=2)+'\n');print('VORTEX_UCI_PASSED!',flush=True)
    finally:d.close()

if __name__=='__main__':main()
