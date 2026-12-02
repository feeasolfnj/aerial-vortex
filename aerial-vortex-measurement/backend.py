"""Independent OAI and Aerial measurement interfaces, all math on Vortex."""
from contextlib import contextmanager
from pathlib import Path
import ctypes as C
import os
import numpy as np

ROOT=Path(os.environ.get('VORTEX_MEAS_ROOT',str(Path.home() / 'vortex-measurement-20261126')))
ASSETS=ROOT/'assets';P=C.c_void_p;U=C.c_uint32;UL=C.c_uint64
class Arg(C.Structure):_fields_=[('p',UL*8),('v',U*16),('f',C.c_float*4)]
def status(r):
    if r:raise RuntimeError('Vortex measurement operation failed')
def ptr(a):return P(a.ctypes.data)
class Buffer:
    def __init__(self,dev,arr):
        self.dev=dev;self.arr=np.array(arr,copy=True,order='C');self.h=P();a=UL();status(dev.lib.meas_alloc(dev.h,self.arr.nbytes,C.byref(self.h),C.byref(a)));self.addr=a.value
        try:self.write()
        except BaseException:self.close();raise
    def write(self):status(self.dev.lib.meas_write(self.dev.h,self.h,ptr(self.arr),self.arr.nbytes))
    def read(self):status(self.dev.lib.meas_read(self.dev.h,self.h,ptr(self.arr),self.arr.nbytes));return self.arr
    def close(self):
        if self.h:status(self.dev.lib.meas_free(self.h));self.h=P()
class Device:
    def __init__(self):
        self.lib=C.CDLL(str(ROOT/'libmeasurement_vortex.so'));self.h=P();caps=(U*4)()
        for name,types in {'meas_create':[C.c_char_p,C.POINTER(P),C.POINTER(U)],'meas_destroy':[P],'meas_alloc':[P,C.c_size_t,C.POINTER(P),C.POINTER(UL)],'meas_free':[P],'meas_write':[P,P,P,C.c_size_t],'meas_read':[P,P,P,C.c_size_t],'meas_launch':[P,U,C.POINTER(Arg),U,U,C.POINTER(UL)]}.items():f=getattr(self.lib,name);f.argtypes=types;f.restype=C.c_int
        status(self.lib.meas_create(os.fsencode(ASSETS),C.byref(self.h),caps));self.cores,self.warps,self.threads,self.nt=caps
    def close(self):
        if self.h:status(self.lib.meas_destroy(self.h));self.h=P()
    @contextmanager
    def buffers(self):
        owned=[]
        def add(x):y=Buffer(self,x);owned.append(y);return y
        try:yield add
        finally:
            for x in reversed(owned):x.close()
    def launch(self,stage,buf,v,f=(),work=None,blocks=None,lmem=0):
        a=Arg();a.p[:len(buf)]=[x.addr for x in buf];a.v[:len(v)]=v;a.f[:len(f)]=f;n=blocks if blocks is not None else (work+self.nt-1)//self.nt;cy=UL();status(self.lib.meas_launch(self.h,stage,C.byref(a),n,lmem,C.byref(cy)));return cy.value

def oai(dev,rx,ch,n0,prev,*,start_rb,rb,start_sym,num_sym,dmrs_symbol,first_carrier,n0_total,gain=1.,repeat=1):
    """rx int16 [ant,14,FFT,2], ch int16 [layer,ant,FFT,2] at measured DMRS.
    n0 is existing OAI per-RB noise (not modified), prev [2,ant]."""
    nr,ns,fft,_=rx.shape;nl=ch.shape[0];carrier=n0.shape[1];jobs=nr*(nl+num_sym)
    assert rx.dtype==ch.dtype==np.int16 and rx.shape==(nr,14,fft,2) and ch.shape==(nl,nr,fft,2)
    assert np.min(rx)>-32768 and np.min(ch)>-32768 and n0.shape==(nr,carrier) and n0.dtype==np.uint32 and prev.shape==(2,nr) and prev.dtype==np.uint32
    assert 1<=nr<=8 and 1<=nl<=4 and 0<=start_rb<carrier and 1<=rb<=carrier-start_rb and rb*12<=fft
    assert 0<=start_sym<=dmrs_symbol<start_sym+num_sym<=14 and 0<=first_carrier<fft and repeat>=1
    assert abs(gain)<=128 and gain*4==round(gain*4) and 0<=n0_total<2**32
    v=[nr,nl,fft,carrier,start_rb,rb,start_sym,num_sym,dmrs_symbol,first_carrier,n0_total]
    with dev.buffers() as alloc:
        rx0,ch0,n0b,pr=[alloc(x) for x in (rx,ch,n0,prev)];table=alloc(np.fromfile(ASSETS/'db.bin','<u4'))
        part=alloc(np.full((jobs,10),np.nan,np.float32));en=alloc(np.full(jobs,0xdeadbeef,np.uint32));ant=alloc(np.full((3,nr),0xdeadbeef,np.uint32));res=alloc(np.full(4,-999,np.int32));cy=[]
        for _ in range(repeat):cy.append([dev.launch(0,[rx0,ch0,part],v,work=jobs*8),dev.launch(1,[rx0,ch0,part,en],v,work=jobs),dev.launch(2,[en,n0b,pr,ant],v,work=nr),dev.launch(3,[table,ant,res],v,[gain],work=1)])
        assert np.array_equal(n0b.read(),n0) and np.array_equal(rx0.read(),rx) and np.array_equal(ch0.read(),ch)
        return dict(energy=en.read().copy(),ant=ant.read().copy(),result=res.read().copy(),cycles=cy,config=v)

AERIAL_FIELDS=('rssi_db','rssi_early_db','rsrp_db','rsrp_early_db','noise_pre_db','noise_post_db','sinr_pre_db','sinr_post_db','noise_early_db','sinr_early_db')
def aerial(dev,iq,h,ree,*,start_rb,dmrs_symbols,early_dmrs,noise_db,early_noise_db,repeat=1):
    """Aerial's full-slot and early RSSI, RSRP and SINR reductions.
    Input IQ is packed FP16; H and last-time inverse Ree are float32.
    One UE with all listed layers; does not itself perform MIMO equalization."""
    nr,ns,carrier,_=iq.shape;nh,nl,_,f,_=h.shape;nd=len(dmrs_symbols)
    assert iq.dtype==np.float16 and iq.shape==(nr,14,carrier,2) and h.dtype==ree.dtype==np.float32 and h.shape==(nh,nl,nr,f,2) and ree.shape==(nl,f)
    assert all(np.isfinite(x).all() for x in (iq,h,ree)) and (ree>=0).all()
    assert 1<=nr<=32 and 1<=nl<=8 and 1<=nh<=4 and 1<=nd<=4 and 1<=early_dmrs<=nd and f%12==0 and f>0 and 0<=start_rb and start_rb*12+f<=carrier
    assert list(dmrs_symbols)==sorted(set(dmrs_symbols)) and all(0<=s<14 for s in dmrs_symbols)
    mask=sum(1<<s for s in dmrs_symbols);v=[nr,nl,carrier,start_rb*12,f,nd,nh,early_dmrs,mask];nj=nr*nd+nh*nl*nr+nl
    with dev.buffers() as alloc:
        x,y,z=[alloc(t) for t in (iq,h,ree)];partial=alloc(np.full(nj,np.nan,np.float32));out=alloc(np.full(nr*nd+10,np.nan,np.float32));cy=[]
        for _ in range(repeat):cy.append([dev.launch(4,[x,y,z,partial],v,blocks=nj,lmem=dev.nt*4),dev.launch(5,[partial,out],v,[noise_db,early_noise_db],work=nr*nd+1)])
        r=out.read().copy();return dict(full=r[:nr*nd].reshape(nd,nr),summary=dict(zip(AERIAL_FIELDS,map(float,r[nr*nd:]))),partial=partial.read().copy(),cycles=cy)
