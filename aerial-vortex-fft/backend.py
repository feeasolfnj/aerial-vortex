"""Native Vortex FFT host API; NumPy is used for buffers and twiddle planning only."""
import ctypes as C
import os
from contextlib import ExitStack
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get('VORTEX_FFT_ROOT', str(Path.home() / 'vortex-fft-20261126')))

class Arg(C.Structure):
    _fields_ = [('p', C.c_uint64*8), ('v', C.c_uint32*16), ('f', C.c_float*4)]

def ck(rc):
    if rc: raise RuntimeError(f'Vortex FFT runtime error {rc}')

class Device:
    def __init__(self):
        self.lib = C.CDLL(str(ROOT/'libfft_vortex.so'))
        h, p, sz = C.c_void_p, C.POINTER, C.c_size_t
        signatures = dict(fft_create=[C.c_char_p,p(h),p(C.c_uint)],fft_destroy=[h],
            fft_alloc=[h,sz,p(h),p(C.c_uint64)],fft_free=[h],
            fft_write=[h,h,h,sz],fft_read=[h,h,h,sz],
            fft_launch=[h,C.c_uint,p(Arg),C.c_uint,C.c_uint,p(C.c_uint64)])
        for name, args in signatures.items():
            fun=getattr(self.lib,name); fun.argtypes=args; fun.restype=C.c_int
        self.h=h(); caps=(C.c_uint*4)(); ck(self.lib.fft_create(os.fsencode(ROOT/'assets'),C.byref(self.h),caps))
        self.cores,self.warps,self.threads,self.nt=tuple(caps)
    def close(self):
        if self.h: ck(self.lib.fft_destroy(self.h)); self.h=C.c_void_p()
    def __enter__(self): return self
    def __exit__(self,*args): self.close()
    def launch(self,stage,buf,v=(),f=(),*,work=None,blocks=None,lmem=0):
        a=Arg(); a.p[:len(buf)]=[b.addr for b in buf]; a.v[:len(v)]=v; a.f[:len(f)]=f
        if blocks is None: blocks=(work+self.nt-1)//self.nt
        cy=C.c_uint64(); ck(self.lib.fft_launch(self.h,stage,C.byref(a),blocks,lmem,C.byref(cy))); return cy.value

class Buf:
    def __init__(self,d,arr):
        self.d=d; self.a=np.array(arr,copy=True,order='C'); self.h=C.c_void_p(); addr=C.c_uint64()
        ck(d.lib.fft_alloc(d.h,self.a.nbytes,C.byref(self.h),C.byref(addr))); self.addr=addr.value
        try: self.put()
        except BaseException: self.close(); raise
    def put(self): ck(self.d.lib.fft_write(self.d.h,self.h,self.a.ctypes.data,self.a.nbytes))
    def read(self):
        ck(self.d.lib.fft_read(self.d.h,self.h,self.a.ctypes.data,self.a.nbytes)); return self.a.copy()
    def close(self):
        if self.h: ck(self.d.lib.fft_free(self.h)); self.h=C.c_void_p()
    def __enter__(self): return self
    def __exit__(self,*args): self.close()

def rev_table(n):
    rev=np.zeros(n,np.uint32); x=np.arange(n,dtype=np.uint32)
    for _ in range(n.bit_length()-1): rev=(rev<<1)|(x&1); x>>=1
    return rev

def q15(dev,x,inverse=False,scale=True,repeat=1):
    x=np.asarray(x,dtype=np.int16); assert x.ndim==3 and x.shape[1:]==(2048,2) and len(x)>0
    n=len(x); twiddle=np.fromfile(ROOT/'assets/q15-twiddle.bin',dtype=np.uint32)
    assert twiddle.size==1024
    with ExitStack() as s:
        inp,tw,rev,tmp,out=[s.enter_context(Buf(dev,a)) for a in (x,twiddle,rev_table(2048),np.zeros_like(x),np.full_like(x,12345))]
        vals=[int(inverse),n,int(scale)]; cycles=[]
        for _ in range(repeat):
            cycles.append([dev.launch(0,[inp,tw,rev,tmp],vals,blocks=n*8,lmem=1024),
                           dev.launch(1,[tmp,tw],vals,work=n*512),
                           dev.launch(2,[tmp,tw,out],vals,work=n*1024)])
        return out.read(),cycles

def plan(n):
    if n<128 or n>8192 or n&(n-1): raise ValueError('FFT supports powers of two, 128 to 8192')
    return (np.exp(-2j*np.pi*np.arange(n//2)/n).astype(np.complex64),rev_table(n))

def factor(n,inverse,norm):
    if norm=='none': return 1.
    if norm=='backward': return 1./n if inverse else 1.
    if norm=='unitary': return 1./np.sqrt(n)
    raise ValueError('bad normalization')

def resident(dev,inp,tw,rev,tmp,out,n,batch,inverse,norm):
    tile=min(n,256); vals=[n,batch,int(inverse),0]; cycles={}
    cycles['tile']=dev.launch(3,[inp,tw,rev,tmp],vals,blocks=batch*(n//tile),lmem=tile*8)
    width=tile*2
    while width<=n:
        vals[3]=width; cycles[f'width{width}']=dev.launch(4,[tmp,tw],vals,work=batch*n//2); width*=2
    cycles['scale']=dev.launch(5,[tmp,out],vals,[factor(n,inverse,norm)],work=batch*n)
    return cycles

def fft(dev,x,inverse=False,norm='backward'):
    x=np.asarray(x,dtype=np.complex64); assert x.ndim==2 and len(x)>0
    b,n=x.shape; t,r=plan(n)
    with ExitStack() as s:
        inp,tw,rev,tmp,out=[s.enter_context(Buf(dev,a)) for a in (x,t,r,np.zeros_like(x),np.full_like(x,1234+1234j))]
        cycles=resident(dev,inp,tw,rev,tmp,out,n,b,inverse,norm)
        return out.read(),cycles

def bluestein(dev,x,inverse=False,norm='unitary'):
    """Arbitrary-length complex DFT/IDFT; Vortex computes both FFT spectra and convolution.

    Tables only (chirp, FFT twiddle, permutation) are generated on the host.
    The 128..8192 convolution widths match Aerial's transform-precoding buckets.
    """
    x=np.asarray(x,dtype=np.complex64); assert x.ndim==2 and len(x)>0
    batch,n=x.shape
    if not 1<=n<=4096: raise ValueError('Bluestein length must be 1..4096')
    m=max(128,1<<(2*n-2).bit_length()); tw,rev=plan(m)
    j=np.arange(n,dtype=np.int64); ang=np.pi*((j*j)%(2*n))/n
    chirp=np.exp((1j if inverse else -1j)*ang).astype(np.complex64)
    b=np.zeros((1,m),np.complex64); b[0,:n]=chirp.conj(); b[0,m-n+1:]=chirp[1:][::-1].conj()
    z=np.zeros((batch,m),np.complex64); zb=np.zeros_like(b)
    with ExitStack() as s:
        inp,ch,t,r,btime,btmp,bfreq,a,atmp,afreq,c,ctmp,out=[s.enter_context(Buf(dev,w)) for w in (x,chirp,tw,rev,b,zb,zb,z,z,z,z,z,np.full_like(x,1234+1234j))]
        cycles={'chirp_pre':dev.launch(10,[inp,ch,a],[m,n,batch],work=batch*m)}
        cycles['chirp_spectrum']=resident(dev,btime,t,r,btmp,bfreq,m,1,False,'none')
        cycles['input_spectrum']=resident(dev,a,t,r,atmp,afreq,m,batch,False,'none')
        cycles['spectra_product']=dev.launch(11,[afreq,bfreq],[m,batch],work=batch*m)
        cycles['convolution']=resident(dev,afreq,t,r,ctmp,c,m,batch,True,'backward')
        cycles['chirp_post']=dev.launch(12,[c,ch,out],[m,n,batch],[factor(n,inverse,norm)],work=batch*n)
        return out.read(),cycles

def cp_plan(n,active,cp,lo):
    if lo is None: lo=(n-active)//2
    cp=np.asarray(cp,dtype=np.int64)
    if cp.ndim!=1 or not len(cp) or np.any(cp<0) or np.any(cp>n) or not 0<=lo<=n-active or active<=0:
        raise ValueError('invalid OFDM dimensions')
    off=np.concatenate(([0],np.cumsum(n+cp))); assert off[-1]<=0xffffffff
    return lo,cp.astype(np.uint32),off[:-1].astype(np.uint32),int(off[-1])

def ofdm_tx(dev,grid,n,cp,lo=None):
    """Centered active grid [symbols,active] -> time-domain IQ with CP, unitary IFFT."""
    grid=np.asarray(grid,dtype=np.complex64); assert grid.ndim==2
    b,f=grid.shape; lo,cp,off,total=cp_plan(n,f,cp,lo); assert len(cp)==b
    t,r=plan(n); z=np.zeros((b,n),np.complex64)
    with ExitStack() as s:
        g,full,tw,rev,tmp,out,c,o,w=[s.enter_context(Buf(dev,a)) for a in (grid,z,t,r,z,z,cp,off,np.zeros(total,np.complex64))]
        cycles={'grid_pack':dev.launch(6,[g,full],[n,b,f,lo],work=b*n)}
        cycles.update(resident(dev,full,tw,rev,tmp,out,n,b,True,'unitary'))
        cycles['cp_insert']=dev.launch(7,[out,c,o,w],[n],blocks=b)
        return w.read(),cycles

def ofdm_rx(dev,wave,n,active,cp,lo=None):
    """Time-domain IQ with CP -> centered active grid, unitary FFT."""
    wave=np.asarray(wave,dtype=np.complex64); lo,cp,off,total=cp_plan(n,active,cp,lo)
    assert wave.ndim==1 and wave.size==total
    b=len(cp); t,r=plan(n); z=np.zeros((b,n),np.complex64)
    with ExitStack() as s:
        w,full,tw,rev,tmp,out,c,o,g=[s.enter_context(Buf(dev,a)) for a in (wave,z,t,r,z,z,cp,off,np.zeros((b,active),np.complex64))]
        cycles={'cp_remove':dev.launch(8,[w,c,o,full],[n],blocks=b)}
        cycles.update(resident(dev,full,tw,rev,tmp,out,n,b,False,'unitary'))
        cycles['grid_extract']=dev.launch(9,[out,g],[n,b,active,lo],work=b*active)
        return g.read(),cycles
