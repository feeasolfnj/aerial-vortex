from contextlib import contextmanager
from pathlib import Path
import ctypes as C
import os
import numpy as np

ROOT=Path(os.environ.get('VORTEX_CTL_ROOT',str(Path.home() / 'vortex-control-20261125')))
ASSETS=ROOT/'assets'
P=C.c_void_p;U=C.c_uint32;UL=C.c_uint64
class Arg(C.Structure):_fields_=[('p',UL*8),('v',U*16),('f',C.c_float*4)]
PDP=np.dtype([('mean','<f4'),('peak','<f4'),('loc','<i4')])

def check(x,msg):
    if not x:raise ValueError(msg)
def status(x):
    if x:raise RuntimeError('native Vortex control operation failed')
def ptr(x):return P(x.ctypes.data)
def half(a):return (a.real.astype(np.float16).astype(np.float32)+1j*a.imag.astype(np.float16).astype(np.float32)).astype(np.complex64)

class DevBuf:
    def __init__(self,dev,shape,dtype,data=None):
        self.dev=dev;self.host=np.empty(shape,dtype);self.h=P();address=UL()
        status(dev.lib.cc_alloc(dev.h,self.host.nbytes,C.byref(self.h),C.byref(address)));self.addr=address.value
        try:
            if data is not None:self.host[...] = data;status(dev.lib.cc_write(dev.h,self.h,ptr(self.host),self.host.nbytes))
        except BaseException:self.close();raise
    def read(self):status(self.dev.lib.cc_read(self.dev.h,self.h,ptr(self.host),self.host.nbytes));return self.host
    def close(self):
        if self.h:status(self.dev.lib.cc_free(self.h));self.h=P()

class Device:
    def __init__(self):
        self.lib=C.CDLL(str(ROOT/'libcontrol_vortex.so'));self.h=P();caps=(U*4)()
        spec={'cc_create':[C.c_char_p,C.POINTER(P),C.POINTER(U)],'cc_destroy':[P],
              'cc_alloc':[P,C.c_size_t,C.POINTER(P),C.POINTER(UL)],'cc_free':[P],
              'cc_write':[P,P,P,C.c_size_t],'cc_read':[P,P,P,C.c_size_t],
              'cc_launch':[P,U,C.POINTER(Arg),U,U,C.POINTER(UL)]}
        for n,types in spec.items():f=getattr(self.lib,n);f.restype=C.c_int;f.argtypes=types
        status(self.lib.cc_create(os.fsencode(ASSETS),C.byref(self.h),caps));self.cores,self.warps,self.threads,self.nt=caps
    def close(self):
        if self.h:status(self.lib.cc_destroy(self.h));self.h=P()
    @contextmanager
    def buffers(self):
        owned=[]
        def create(shape,dtype,data=None):
            y=DevBuf(self,shape,dtype,data);owned.append(y);return y
        try:yield create
        finally:
            for x in reversed(owned):x.close()
    def launch(self,stage,buffers,v=(),f=(),work=None,blocks=None,lmem=0):
        a=Arg();a.p[:len(buffers)]=[x.addr for x in buffers];a.v[:len(v)]=v;a.f[:len(f)]=f
        n=blocks if blocks is not None else (work+self.nt-1)//self.nt;cy=UL();status(self.lib.cc_launch(self.h,stage,C.byref(a),n,lmem,C.byref(cy)));return cy.value

def f0_table():
    return (np.fromfile(ASSETS/'pucch0_base.bin','<c8').reshape(30,12),np.fromfile(ASSETS/'pucch0_phase.bin','<c8').reshape(12,12))

def f0_reference_params(hop_id,slot,start,ns,group_hop=False,freq_hop=False):
    from geometry import gold_reference
    check(0<=hop_id<=1023 and 0<=slot<160 and ns in (1,2) and 0<=start<=14-ns,'PUCCH scheduling parameters')
    if group_hop:
        offs=16*slot;g=gold_reference(hop_id//30,offs+16)
        gh=[sum(g[offs+8*k+j]<<j for j in range(8))%30 for k in range(2)]
        u=[(hop_id%30+gh[0])%30,(hop_id%30+(gh[1] if freq_hop else gh[0]))%30]
    else:u=[hop_id%30]*2
    offs=14*8*slot+8*start;g=gold_reference(hop_id,offs+8*ns)
    common=[sum(g[offs+8*k+j]<<j for j in range(8)) for k in range(ns)]
    return u,common+[0]*(2-ns)

def pucch0(device,iq,hop_id,slot,start,cs0,nh,srflag,threshold=1.,group_hop=False,freq_hop=False):
    """One UCI, compact (symbol, antenna, tone) frequency-domain view."""
    z=np.asarray(iq);check(z.ndim==3 and z.shape[2]==12 and z.shape[0] in (1,2) and 1<=z.shape[1]<=16 and np.iscomplexobj(z),'PUCCH input')
    ns,nr,_=z.shape;check(0<=cs0<12 and nh in (0,1,2) and (nh>0 or srflag) and np.isfinite(threshold) and threshold>0,'PUCCH UCI parameters');u,common=f0_reference_params(hop_id,slot,start,ns,group_hop,freq_hop)
    base,phase=f0_table();cycles=[]
    with device.buffers() as alloc:
        rx=alloc(z.shape,np.complex64,half(z));bt=alloc(base.shape,np.complex64,base);pt=alloc(phase.shape,np.complex64,phase)
        e=alloc((ns,12),np.float32);r=alloc(ns,np.float32);bits=alloc(6,np.uint32);metrics=alloc(4,np.float32)
        cycles.append(device.launch(0,[rx,bt,pt,e,r],(ns,nr,*u),work=ns*12))
        cycles.append(device.launch(1,[e,r,bits,metrics],(ns,nr,nh,int(srflag),cs0,*common),(threshold,),work=1))
        values=bits.read().tolist();m=metrics.read().tolist();energies=e.read().copy()
    return dict(detected=bool(values[0]),harq=values[1:1+nh],sr=values[3],bad_confidence=values[4],hypothesis=values[5],peak=m[0],threshold=m[1],rsrp_linear=m[2],rssi_linear=m[3],correlation=energies,cycles=cycles)

def prach(device,iq,refs,ncs,kbar,scs,threshold=10.,noncoherent=1):
    """Unrestricted PRACH root refs in cuPHY frequency-domain convention.

    Inputs: compact ORAN samples (Rx ant, repetitions, 144/864 tones) and
    root references (roots, 139/839). Explicit root refs are configuration,
    not detected answers. Ncs==0 and restricted sets are currently excluded.
    """
    z=np.asarray(iq);ref=np.asarray(refs);check(z.ndim==3 and ref.ndim==2 and np.iscomplexobj(z) and np.iscomplexobj(ref),'PRACH shapes')
    nr,rep,loran=z.shape;roots,l=ref.shape;check((l,loran) in ((139,144),(839,864)) and 1<=nr<=32 and 1<=rep<=12,'PRACH dimensions')
    check(1<=ncs<=l and 0<=kbar<=loran-l and 1<=noncoherent<=rep and scs>0 and np.isfinite(threshold) and threshold>0,'PRACH setup')
    check(roots==(64+(l//ncs)-1)//(l//ncs),'root count must cover 64 unrestricted preambles')
    nf=256 if l==139 else 1024;tw=np.fromfile(ASSETS/f'ifft{nf}.bin','<c8');v=(l,nf,loran,nr,roots,rep,noncoherent,kbar,nf.bit_length()-1,ncs);cycles=[]
    with device.buffers() as alloc:
        x=alloc(z.shape,np.complex64,half(z));r=alloc(ref.shape,np.complex64,half(ref));w=alloc(tw.shape,np.complex64,tw)
        fft=alloc((nr,roots,noncoherent,nf),np.complex64);p=alloc((nr,64),PDP);rss=alloc(nr,np.float32);avg=alloc(64,PDP);idx=alloc(65,np.uint32);metrics=alloc(4,np.float32)
        cycles.append(device.launch(2,[x,r,fft],v,work=nr*roots*noncoherent*nf))
        cycles.append(device.launch(3,[fft,w],v,blocks=nr*roots*noncoherent,lmem=nf*8))
        cycles.append(device.launch(4,[fft,p],v,work=nr*64));cycles.append(device.launch(5,[x,rss],v,work=nr))
        cycles.append(device.launch(6,[p,rss,avg,idx,metrics],v,(threshold,),work=1))
        raw=idx.read();det=raw[1:1+raw[0]].tolist();m=metrics.read().tolist();pd=avg.read().copy();allpd=p.read().copy();fi=fft.read().copy()
    return dict(preambles=det,delays_seconds=[max(0,int(pd[b]['loc']))/(nf*scs) for b in det],powers=[float(pd[b]['peak']) for b in det],rssi=m[0],noise=m[2],threshold=m[3],pdp=allpd,fft=fi,cycles=cycles)

def f1_configuration(ns,hop_id,slot,start,cs0,occ):
    from geometry import gold_reference
    check(4<=ns<=14 and 0<=hop_id<=1023 and 0<=slot<160 and 0<=start<=14-ns and 0<=cs0<12,'F1 scheduling')
    dm=(ns+1)//2;da=ns//2;check(0<=occ<min(dm,da),'F1 OCC')
    off=14*8*slot+8*start;g=gold_reference(hop_id,off+8*ns)
    cs=np.array([(sum(g[off+8*i+j]<<j for j in range(8))+cs0)%12 for i in range(ns)],np.uint32)
    w=np.empty(ns,np.complex64)
    for parity,n in ((0,dm),(1,da)):w[parity::2]=np.fromfile(ASSETS/f'f1_tOCC_{n}.bin','<c8').reshape(n,n)[occ]
    wt=['Wt1_2_2','Wt_3_2','Wt1_3_3','Wt_4_3','Wt_4_4','Wt_5_4','Wt_5_5','Wt_6_5','Wt_6_6','Wt_7_6','Wt_7_7'][ns-4]
    b=np.fromfile(ASSETS/'f1_rBase.bin','<c8').reshape(30,12);p=np.fromfile(ASSETS/'f1_csPhaseRamp.bin','<c8').reshape(12,12);s=np.fromfile(ASSETS/'f1_s.bin','<c8');wf=np.fromfile(ASSETS/'f1_Wf.bin','<f4').reshape(12,12);wt=np.fromfile(ASSETS/f'f1_{wt}.bin','<f4').reshape(dm,da);noise=np.fromfile(ASSETS/'f1_W_noiseIso.bin','<f4').reshape(8,12)
    return b,p,s,w,cs,wf,wt,noise

def pucch1(device,iq,hop_id,slot,start,cs0,occ,nh,srflag,scs=30000,threshold=1.):
    """One non-hopping Format1 UCI with original Wf/Wt/noise/OCC tables."""
    x=np.asarray(iq);check(x.ndim==3 and x.shape[2]==12 and 1<=x.shape[1]<=4 and np.iscomplexobj(x),'F1 IQ tensor')
    ns,nr,_=x.shape;check(nh in (0,1,2) and (nh>0 or srflag) and scs>0 and np.isfinite(threshold) and threshold>0,'F1 configuration');b,p,s,w,cs,wf,wt,noise=f1_configuration(ns,hop_id,slot,start,cs0,occ);v=(ns,nr,hop_id%30,nh,int(srflag));cy=[]
    with device.buffers() as alloc:
        rx=alloc(x.shape,np.complex64,half(x));base=alloc(b.shape,np.complex64,b);phase=alloc(p.shape,np.complex64,p);shift=alloc(s.shape,np.complex64,s);oc=alloc(w.shape,np.complex64,w);c=alloc(cs.shape,np.uint32,cs);z=alloc(x.shape,np.complex64)
        f=alloc(wf.shape,np.float32,wf);t=alloc(wt.shape,np.float32,wt);h=alloc((ns//2,nr,12),np.complex64);n=alloc(noise.shape,np.float32,noise);bits=alloc(5,np.uint32);m=alloc(8,np.float32)
        cy.append(device.launch(11,[rx,base,phase,shift,oc,c,z],v,work=x.size));cy.append(device.launch(12,[z,f,t,shift,h],v,work=ns//2*nr*12));cy.append(device.launch(13,[rx,z,h,n,shift,bits,m],v,(threshold,scs),work=1));q=bits.read().tolist();stats=m.read().tolist();est=h.read().copy();despread=z.read().copy()
    return dict(detected=bool(q[0]),harq=q[1:1+nh],sr=q[3],bad_confidence=q[4],qam=complex(stats[0],stats[1]),threshold=stats[2],rsrp=stats[3],rssi=stats[4],noise=stats[5],ta_us=stats[6],h=est,z=despread,cycles=cy)
