#!/usr/bin/env python3
"""Synthetic, independently checked link fixtures for native control kernels."""
from pathlib import Path
import json
import os
import numpy as np
from backend import Device,ROOT,pucch0,pucch1,prach,f0_table,f0_reference_params,half,f1_configuration


def f0_expected(idx,nh,sr):
    if nh==0:return [],1
    if nh==1:return [idx&1],int(sr and idx in (1,2)) if sr else 0
    h=idx>>1 if sr else idx
    return [h&1,(h>>1)&1],int(sr and (idx&1))


def test_f0(d):
    base,phase=f0_table();rng=np.random.default_rng(20261125);rows=[]
    for nh,sr in ((0,True),(1,False),(1,True),(2,False),(2,True)):
        offs=[0] if nh==0 else [0,6] if nh==1 and not sr else [0,9,3,6] if nh==1 or not sr else [0,1,9,10,3,4,6,7]
        for idx,off in enumerate(offs):
            ns=1+(idx%2);nr=2;hop=41+idx;slot=3+idx;start=14-ns;cs0=(idx+7)%12;hopflag=ns==2;u,common=f0_reference_params(hop,slot,start,ns,hopflag,hopflag)
            h=np.array([.72+.1j,.45-.17j]);z=np.empty((ns,nr,12),np.complex64)
            for s in range(ns):z[s]=h[:,None]*(base[u[s]]*phase[(common[s]+cs0+off)%12])[None,:]
            z+=.002*(rng.standard_normal(z.shape)+1j*rng.standard_normal(z.shape));v=pucch0(d,z,hop,slot,start,cs0,nh,sr,group_hop=hopflag,freq_hop=hopflag)
            ref=np.empty((ns,12))
            for s in range(ns):ref[s]=np.sum(np.abs(half(z)[s]@np.conjugate(base[u[s]][None,:]*phase).T)**2,axis=0)
            np.testing.assert_allclose(v['correlation'],ref,rtol=2e-4,atol=1e-6)
            assert v['detected'] and (v['harq'],v['sr'])==f0_expected(idx,nh,sr),(nh,sr,idx,v)
            assert v['hypothesis']==idx and not v['bad_confidence'];rows.append(dict(nh=nh,sr=sr,idx=idx,cycles=v['cycles']))
    dtx=pucch0(d,np.zeros((2,2,12),np.complex64),41,3,12,3,2,True)
    assert not dtx['detected'] and dtx['harq']==[2,2] and dtx['sr']==0
    print(f'PUCCH0: {len(rows)} HARQ/SR cases, all 12 correlation bins and DTX PASS',flush=True)
    return rows


def reference_prach(z,refs,ncs,kbar,nc,thr0):
    nr,rep,loran=z.shape;roots,l=refs.shape;nf=256 if l==139 else 1024;fft=np.empty((nr,roots,nc,nf),np.complex128);z=half(z);refs=half(refs)
    for g in range(nc):
        start=g*(rep//nc);end=rep if g+1==nc else start+rep//nc
        corr=z[:,start:end,kbar:kbar+l].mean(axis=1)[:,None,:]*refs[None,:,:].conj();fft[:,:,g]=np.fft.ifft(corr,n=nf,axis=-1)*nf
    mean=np.empty((nr,64));peak=np.empty((nr,64));loc=np.empty((nr,64),int);nz=l//ncs;zone=(ncs*nf+l-1)//l;gap=nf//l
    for b in range(64):
        shift=((b%nz)*ncs*nf+l-1)//l;ix=(nf-shift+np.arange(zone)-gap)%nf;power=(np.abs(fft[:,b//nz,:,ix])**2).mean(axis=2).T/(l*l)
        # NumPy advanced indexing places the selected bin axis first.
        assert power.shape==(nr,zone),power.shape
        mean[:,b]=power.mean(axis=1);peak[:,b]=power.max(axis=1);loc[:,b]=power.argmax(axis=1)-gap
    am=mean.mean(axis=0);ap=peak.mean(axis=0);locs=loc[peak.argmax(axis=0),np.arange(64)];p1=am.mean();noise=ap<p1*thr0;p2=am[noise].mean() if noise.any() else 0.;rssi=np.mean(np.abs(z)**2);threshold=max(min(rssi,1)*.01,p2*thr0);det=np.flatnonzero(ap>threshold).tolist()
    return fft,mean,peak,loc,det,locs,threshold


def test_prach(d):
    rows=[];rng=np.random.default_rng(20261126)
    for l,ncs,kbar,scs,rep,nc,targets in ((139,13,2,30000,2,2,[(3,2,.66),(17,1,.51)]),(839,13,12,1250,2,1,[(7,3,.7),(41,4,.52)])):
        nf,loran=(256,144) if l==139 else (1024,864);roots=(64+(l//ncs)-1)//(l//ncs);k=np.arange(l);nz=l//ncs
        refs=np.array([np.exp(-1j*np.pi*(u+1)*k*(k+1)/l) for u in range(roots)],np.complex64)
        z=np.zeros((2,rep,loran),np.complex64);h=np.array([.82+.11j,.74-.20j]);
        for b,delay,amp in targets:
            sig=refs[b//nz]*np.exp(2j*np.pi*k*((b%nz)*ncs/l-delay/nf));z[:,:,kbar:kbar+l]+=amp*h[:,None,None]*sig[None,None,:]
        z+=.001*(rng.standard_normal(z.shape)+1j*rng.standard_normal(z.shape));r=prach(d,z,refs,ncs,kbar,scs,threshold=12.,noncoherent=nc)
        f,mean,peak,loc,det,locs,threshold=reference_prach(z,refs,ncs,kbar,nc,12.)
        np.testing.assert_allclose(r['fft'],f,rtol=5e-5,atol=2e-4);np.testing.assert_allclose(r['pdp']['mean'],mean,rtol=2e-4,atol=1e-8);np.testing.assert_allclose(r['pdp']['peak'],peak,rtol=2e-4,atol=1e-8)
        np.testing.assert_array_equal(r['pdp']['loc'],loc);assert r['preambles']==det and set(b for b,_,_ in targets)<=set(det),(l,det,targets)
        np.testing.assert_allclose(r['threshold'],threshold,rtol=1e-4,atol=1e-7);row=dict(L_RA=l,Nfft=nf,roots=roots,preambles=det,delays_seconds=r['delays_seconds'],powers=r['powers'],cycles=r['cycles']);rows.append(row);print('PRACH '+json.dumps(row),flush=True)
    print('PRACH 256 and 1024 IFFT, complete PDP and detection reference PASS',flush=True);return rows


def test_f1(d):
    rng=np.random.default_rng(202611251);rows=[]
    for ns in range(4,15):
        nr=2;hop=41+ns;slot=ns;start=14-ns;cs0=ns%12;occ=(ns-4)%(ns//2);nh=1 if ns%2 else 2;sr=bool(ns%3);idx=ns% (1<<nh)
        b,p,s,w,cs,wf,wt,n=f1_configuration(ns,hop,slot,start,cs0,occ)
        ref=np.array([np.conj(b[hop%30]*p[:,cs[j]]*w[j]) for j in range(ns)])
        h=np.array([.85+.12j,.65-.2j]);z=ref[:,None,:]*h[None,:,None]
        symbol=complex(1-2*(idx&1),1-2*((idx&1) if nh==1 else ((idx>>1)&1)))/np.sqrt(2.)
        z[1::2]*=symbol;z+=.001*(rng.standard_normal(z.shape)+1j*rng.standard_normal(z.shape))
        a=pucch1(d,z,hop,slot,start,cs0,occ,nh,sr)
        expected=half(z)*ref.conj()[:,None,:];expected[::2]*=s[None,None,:]
        hest=np.einsum('kj,mrj,md->drk',wf,expected[::2],wt)*s.conj()[None,None,:];qam=np.sum(expected[1::2]*hest.conj())
        np.testing.assert_allclose(a['z'],expected,rtol=2e-5,atol=2e-6);np.testing.assert_allclose(a['h'],hest,rtol=2e-5,atol=2e-6);np.testing.assert_allclose(a['qam'],qam,rtol=2e-5,atol=1e-5)
        assert a['detected'] and a['harq']==[(idx>>k)&1 for k in range(nh)] and a['sr']==int(sr),(ns,a)
        rows.append(dict(symbols=ns,occ=occ,nh=nh,harq=a['harq'],sr=a['sr'],cycles=a['cycles']))
    a=pucch1(d,np.zeros((8,2,12),np.complex64),41,1,6,0,1,2,True);assert not a['detected'] and a['harq']==[2,2]
    print('PUCCH1: 11 symbol-length cases, original Wf/Wt and QAM reference + DTX PASS',flush=True);return rows


def main():
    d=Device()
    try:
        f0=test_f0(d);r=test_prach(d);f1=test_f1(d);libs=Path('/proc/self/maps').read_text();assert 'libcuda.so' not in libs and 'libcudart.so' not in libs and 'libvortex' in libs
        result=dict(status='passed',driver=os.environ.get('VORTEX_DRIVER'),cores=d.cores,warps=d.warps,threads=d.threads,pucch0=f0,pucch1=f1,prach=r)
        (ROOT/('control-'+str(result['driver'])+'.json')).write_text(json.dumps(result,indent=2)+'\n');print('VORTEX_CONTROL_PASSED!',flush=True)
    finally:d.close()

if __name__=='__main__':main()
