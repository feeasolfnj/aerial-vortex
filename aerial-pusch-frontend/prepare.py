#!/usr/bin/env python3
"""Independent CPU references for fixed-profile Aerial front-end adaptation."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
dec=load('decoder_ref',HERE.parent/'aerial-pusch-decoder'/'prepare.py')
sym=dec.symbol
QPSK=np.float32(.7071068);QAM=np.float32(1/np.sqrt(10));DEF_R=np.float32(3981.071705534973)
F,SYM,NP,E=600,13,300,13800
CINIT=(1234<<15)+41
DMRS_SYM=[0,5,10];DMRS_ID=41;SLOT=0;SCID=0

def iq(z):return np.stack((z.real,z.imag),axis=-1).astype(np.float32)
def cmul(x,y):
    return np.stack((x[...,0]*y[...,0]-x[...,1]*y[...,1],x[...,0]*y[...,1]+x[...,1]*y[...,0]),axis=-1).astype(np.float32)
def con(x):
    y=x.copy();y[...,1]=-y[...,1];return y
def pack32(x):
    b=np.packbits(x,bitorder='little');return np.pad(b,(0,(-len(b))%4)).view('<u4')
def parts(x):return np.stack((x['re'].astype(np.float32),x['im'].astype(np.float32)),axis=-1)

def main():
    coeffpath,decroot,out=map(Path,sys.argv[1:4]);out.mkdir(parents=True,exist_ok=True)
    with h5py.File(coeffpath,'r') as f:
        w=f['WFreq4'][:].astype(np.float32);shift=parts(f['ShiftSeq4'][0]);unshift=parts(f['UnShiftSeq4'][0]);
    assert w.shape==(3,24,25) and shift.shape==(24,2) and unshift.shape==(49,2)
    for name,x in [('wfreq',w),('shift',shift),('unshift',unshift)]:x.astype('<f4').tofile(out/(name+'.bin'))
    base=decroot/'link50';c=np.fromfile(base/'hard.bin',np.uint8).reshape(2,68*352);payload=np.fromfile(base/'payload.bin',np.uint8)
    table=np.fromfile(base/'table.bin',dtype='<u4');final=dec.rm(c,352,7464,E,4);assert len(final)==27600
    packed=pack32(final);scramble=final^sym.gold_reference(CINIT,len(final));scrpacked=pack32(scramble)
    pilots=np.empty((3,NP,2),np.float32)
    for t,s in enumerate(DMRS_SYM):
        ci=((1<<17)*(14*SLOT+s+1)*(2*DMRS_ID+1)+2*DMRS_ID+SCID)&0x7fffffff
        bits=sym.gold_reference(ci,2*NP).reshape(NP,2).astype(np.float32)
        pilots[t]=(1-2*bits)*QPSK
    data=scramble.reshape(-1,4).astype(np.float32)
    symbols=np.column_stack(((1-2*data[:,0])*(1+2*data[:,2])*QAM,(1-2*data[:,1])*(1+2*data[:,3])*QAM)).astype(np.float32)
    valid=np.ones((SYM,F),bool);valid[DMRS_SYM,::2]=False;tx=np.zeros((SYM,F,2),np.float32);tx[valid]=symbols
    for t,s in enumerate(DMRS_SYM):tx[s,::2]=pilots[t]
    fs=np.arange(F,dtype=np.float64)
    # Static frequency-domain two-tap response at 30 kHz SCS; no time-varying/CFO path.
    flat=np.full(F,.88+.16j,np.complex128)
    two=.86*np.exp(.17j)+.17*np.exp(-2j*np.pi*fs*(30e3*.3e-6)+.5j)
    cases=[('link50-front-flat',flat,None),('link50-front-selective',two,None),('link50-front-awgn18',two,18.)]
    for name,hc,snr in cases:
        folder=out/name;folder.mkdir(exist_ok=True);h=iq(hc)
        rng=np.random.default_rng(2026112503)
        variance=0. if snr is None else 10**(-snr/10)
        noise=rng.normal(0,np.sqrt(variance/2),(SYM,F,2)).astype(np.float32)
        y=cmul(h[None],tx)+noise
        rx=np.zeros((14,1272,2),np.float16);rx[:SYM,:F]=y.astype(np.float16)
        # LS independently from generated reference pilots and received IQ.
        ls_vals=[cmul(rx[s,:F:2].astype(np.float32),con(pilots[t])) for t,s in enumerate(DMRS_SYM)]
        ls=((ls_vals[0]+ls_vals[1])+ls_vals[2])/np.float32(3)
        # Explicit Aerial grid-0, 4PRB/2PRB legacy filter indexing. Use matrix
        # multiply in FP64 as an independent arithmetic implementation.
        hest=np.empty((F,2),np.float32)
        for cluster in range(25):
            start=0 if cluster==0 else 46 if cluster==24 else 2*cluster-1
            filt=1 if cluster==0 else 2 if cluster==24 else 0
            offset=0 if cluster==0 else 24 if cluster==24 else 12
            p=ls[start*6:start*6+24].astype(np.float64);s=shift.astype(np.float64)
            pz=(p[:,0]+1j*p[:,1])*(s[:,0]+1j*s[:,1]);z=pz@w[filt,:,1:25].astype(np.float64)
            u=unshift[offset+1:offset+25].astype(np.float64);z*= (u[:,0]+1j*u[:,1])*np.sqrt(2.)
            hest[cluster*24:cluster*24+24]=iq(z)
        residual=[]
        for t,s in enumerate(DMRS_SYM):
            residual.append(rx[s,:F:2].astype(np.float32)-cmul(hest[::2],pilots[t]))
        res=np.stack(residual).astype(np.float64);noise_est=float(np.mean(np.sum(res*res,axis=-1)))
        inv=np.float32(min(float(DEF_R),1/max(noise_est,1e-30)))
        sym.R=inv
        _,_,_,_,_,llr,_=sym.mathematical_reference(rx,hest,ordered=True)
        nmse=float(np.sum((hest-h).astype(np.float64)**2)/np.sum(h.astype(np.float64)**2))
        assert nmse<.05, (name,nmse)
        expected_errors=int(np.count_nonzero((llr<0)!=final))
        scale=1/512 if snr is None else 1/16
        dec.fixture(decroot,name,352,14856,7464,E,4,scale,table,payload,c,final,llr,
            note='Actual Vortex front-end fixture with independent IQ, WFreq4 channel estimate, and estimated noise reference')
        for key,val in dict(coded=packed,scrambled=scrpacked,dmrs=pilots,grid=tx,htrue=h,noise=noise,rx=rx,ls=ls,hest=hest,noise_est=np.array([noise_est,inv],np.float32)).items():
            np.asarray(val).tofile(folder/(key+'.bin'))
        info=dict(name=name,slot=SLOT,dmrs_id=DMRS_ID,scid=SCID,cinit=CINIT,dmrs_symbols=DMRS_SYM,nominal_noise_variance=variance,
                  esn0_db=snr,noise_estimate=noise_est,noise_inv=float(inv),estimated_channel_nmse=nmse,initial_hard_errors=expected_errors,
                  channel_model='ideal static SISO frequency domain, no CFO/time variation; 30 kHz SCS')
        (folder/'fixture.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info),flush=True)
    (out/'manifest.json').write_text(json.dumps(dict(coeff_file=str(coeffpath),sha256=hashlib.sha256(coeffpath.read_bytes()).hexdigest(),
        filter='WFreq4, ShiftSeq4, UnShiftSeq4; Aerial 4 input PRB/2 output PRB path, grid0; static time-averaged LS'),indent=2)+'\n')

if __name__=='__main__':main()
