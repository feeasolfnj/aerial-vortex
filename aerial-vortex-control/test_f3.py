#!/usr/bin/env python3
import os,json
from pathlib import Path
import numpy as np
from backend import Device,ROOT,ASSETS,half
from geometry import gold_reference
from polar import encode_segment
from uci import f3_config,f3_receive,short_reference_encode

def main():
    rng=np.random.default_rng(202611254);d=Device();rows=[]
    try:
        for rb,ns,additional,Qm,A in ((1,4,False,2,3),(1,5,False,1,2),(2,8,False,2,25),(3,10,True,1,12),(4,14,True,2,32)):
            start=14-ns;kw=dict(slot=3,start=start,hop_id=41,rnti=1234,data_id=77,additional=additional,Qm=Qm);p,cs,prime,q,u,E,seed=f3_config(ns,rb,**kw);F=12*rb;dm,da=p['dmrs'],p['data'];nd,na=len(dm),len(da)
            x=rng.integers(0,2,(1,A),np.uint8);tx=short_reference_encode(x[0],E,Qm) if A<=11 else encode_segment(d,x,E)[1][0];a=(tx^np.asarray(gold_reference(seed,E),np.uint8)).astype(np.float32)
            if Qm==2:
                z=a.reshape(-1,2);symbols=((1-2*z[:,0])+1j*(1-2*z[:,1]))/np.sqrt(2.)
            else:symbols=(1-2*a)*(1+1j)/np.sqrt(2.)*np.exp(.5j*np.pi*(np.arange(E)%2))
            s=symbols.reshape(na,F);grid=np.zeros((ns,F),np.complex64);grid[da]=np.fft.fft(s,axis=1)/np.sqrt(F)
            if F<36:
                phi=np.fromfile(ASSETS/f'f3_phi{F}.bin',np.int8).reshape(30,F);base=half(np.exp(1j*np.pi*phi[u]/4))
            else:
                m=np.arange(F)%prime;base=np.exp(-1j*np.pi*(q*m*(m+1)%(2*prime))/prime)
            rot=np.fromfile(ASSETS/'pucch0_phase.bin','<c8').reshape(12,12);pil=np.array([base*rot[cs[j],np.arange(F)%12] for j in dm]);grid[dm]=pil
            h=np.array([.84+.12j,.72-.21j]);iq=grid[:,None,:]*h[None,:,None]+.002*(rng.standard_normal((ns,2,F))+1j*rng.standard_normal((ns,2,F)))
            r=f3_receive(d,iq,A,L=1,**kw);np.testing.assert_array_equal(r['payload'],x);assert not r['dtx']
            np.testing.assert_allclose(r['pilots'],pil,atol=1e-6,rtol=2e-6)
            ls=half(iq)[dm]*pil[:,None,:].conj();W=np.fromfile(ASSETS/f'f3_W{min(rb,4)}.bin','<c8').reshape(12*min(rb,4),-1);hest=np.empty_like(ls)
            for off in range(0,F,W.shape[0]):hest[:,:,off:off+W.shape[0]]=np.einsum('kj,srj->srk',W,ls[:,:,off:off+W.shape[0]])
            np.testing.assert_allclose(r['h'],hest,rtol=4e-5,atol=4e-6);np.testing.assert_allclose(r['idft'],np.fft.ifft(r['eq'],axis=1)*np.sqrt(F),rtol=1e-4,atol=1e-5)
            row=dict(rb=rb,symbols=ns,additional_DMRS=additional,Qm=Qm,A=A,E=E,front_cycles=r['cycles'],decoder_cycles=r['decoder_cycles']);rows.append(row);print('F3 '+json.dumps(row),flush=True)
        libs=Path('/proc/self/maps').read_text();assert 'libcuda.so' not in libs and 'libcudart.so' not in libs and 'libvortex' in libs
        (ROOT/('f3-'+os.environ.get('VORTEX_DRIVER','simx')+'.json')).write_text(json.dumps(dict(status='passed',rows=rows),indent=2)+'\n');print('VORTEX_PUCCH3_PASSED!',flush=True)
    finally:d.close()
if __name__=='__main__':main()
