"""Host-side orchestration, native Vortex device operations only."""
import ctypes as C
import os
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT=Path(os.environ.get('VORTEX_MIMO_ROOT',str(Path.home() / 'vortex-mimo-20261126')))
class Arg(C.Structure):
    _fields_=[('p',C.c_uint64*8),('v',C.c_uint32*16),('f',C.c_float*4)]
class CodeArg(C.Structure):
    _fields_=[('p',C.c_uint64*6),('v',C.c_uint32*9)]
def ck(rc):
    if rc:raise RuntimeError(f'Vortex MIMO runtime error {rc}')

class Device:
    def __init__(self,profile=None,stage_count=None):
        self.lib=C.CDLL(str(ROOT/'libmimo_vortex.so')); h,p,sz=C.c_void_p,C.POINTER,C.c_size_t
        for name,args in dict(mimo_create=[C.c_char_p,C.c_uint,p(h),p(C.c_uint)],mimo_destroy=[h],mimo_alloc=[h,sz,p(h),p(C.c_uint64)],mimo_free=[h],mimo_write=[h,h,h,sz],mimo_read=[h,h,h,sz],mimo_launch=[h,C.c_uint,h,sz,C.c_uint,C.c_uint,p(C.c_uint64)]).items():
            fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=C.c_int
        self.h=h();cap=(C.c_uint*4)();ck(self.lib.mimo_create(os.fsencode(profile or ROOT/'assets'),stage_count or (17 if profile else 8),C.byref(self.h),cap));self.cores,self.warps,self.threads,self.nt=tuple(cap)
    def close(self):
        if self.h:ck(self.lib.mimo_destroy(self.h));self.h=C.c_void_p()
    def __enter__(self):return self
    def __exit__(self,*args): self.close()
    def launch(self,stage,buf,v=(),f=(),*,work=None,blocks=None,lmem=0,code=False):
        a=CodeArg() if code else Arg();a.p[:len(buf)]=[b.addr for b in buf];a.v[:len(v)]=v
        if not code:a.f[:len(f)]=f
        if blocks is None:blocks=(work+self.nt-1)//self.nt
        cy=C.c_uint64();ck(self.lib.mimo_launch(self.h,stage,C.byref(a),C.sizeof(a),blocks,lmem,C.byref(cy)));return cy.value

class Buf:
    def __init__(self,d,arr):
        self.d=d;self.a=np.array(arr,copy=True,order='C'); self.h=C.c_void_p();addr=C.c_uint64(); ck(d.lib.mimo_alloc(d.h,self.a.nbytes,C.byref(self.h),C.byref(addr)));self.addr=addr.value
        try:self.put()
        except BaseException:self.close();raise
    def put(self):ck(self.d.lib.mimo_write(self.d.h,self.h,self.a.ctypes.data,self.a.nbytes))
    def read(self):ck(self.d.lib.mimo_read(self.d.h,self.h,self.a.ctypes.data,self.a.nbytes));return self.a.copy()
    def close(self):
        if self.h:ck(self.d.lib.mimo_free(self.h));self.h=C.c_void_p()
    def __enter__(self):return self
    def __exit__(self,*args): self.close()

def pack(bits):
    a=np.asarray(bits,np.uint8).reshape(-1);return np.packbits(np.pad(a,(0,(-len(a))%32)),bitorder='little').view('<u4')
def unpack(words,n):return np.unpackbits(np.ascontiguousarray(words).view(np.uint8),bitorder='little')[:n]
def qam(q):
    def gray(k):
        m=1
        for j in range(q//2-1,0,-1):m=(1<<(q//2-j))-(1-2*((k>>j)&1))*m
        return (1-2*(k&1))*m/np.sqrt(2*(2**q-1)/3)
    return np.array([gray(j) for j in range(1<<(q//2))],np.float32)

@lru_cache(maxsize=2)
def wfreq_tables(fi):
    import h5py
    sdk=Path(os.environ.get('AERIAL_SDK',str(Path.home() / 'aerial-cuda-accelerated-ran')));suffix='' if fi==8 else '4'
    def comp(a):
        x=np.stack((a['re'],a['im']),axis=-1)[0].astype(np.float32)
        return np.ascontiguousarray(x).view(np.complex64).reshape(-1)
    with h5py.File(sdk/'testVectors/cuPhyChEstCoeffs.h5','r') as h:
        w=np.array(h['WFreq'+suffix][:],np.float32).reshape(3,fi*6,fi*6+1)
        sh=comp(h['ShiftSeq'+suffix][:]);un=comp(h['UnShiftSeq'+suffix][:])
    assert sh.size==fi*6 and un.size==fi*12+1
    return w,sh,un

def coding_buffers(dev,s,p,profile,payload):
    def buf(a): return s.enter_context(Buf(dev,a))
    def z(n,t):return buf(np.zeros(n,t))
    a,cb,kb,w,n,m,nnz,zz,g=[p[k] for k in ('A','CB','KB','W','N','M','NNZ','Z','G')];gw=(g+31)//32
    assert len(payload)==a//8
    width=p['TBCRC'];poly=0x1021 if width==16 else 0x864cfb;ct=[]
    for i in range(256):
        x=i<<(width-8)
        for _ in range(8): x=((x<<1)&((1<<width)-1))^(poly if (x>>(width-1)) else 0)
        ct.append(x)
    c=dict(payload=buf(payload),cb=z(cb*kb*w,np.uint32),code=z(cb*n*w,np.uint32),parity=z(cb*4*w,np.uint32),bits=z(gw,np.uint32),tab=buf(np.fromfile(profile/'table.bin','<u4')),lut=buf(np.fromfile(profile/'gold_lut.bin','<u4')),crc_table=buf(np.array(ct,np.uint32)),llr=z(g,np.float32),app=z(cb*n*zz,np.float32),soft=z(cb*n*zz,np.float32),msg=z(cb*nnz*zz,np.float32),hard=z(cb*n*zz,np.uint8),stat=z(cb*2,np.uint32),output=z(a//8,np.uint8),crc=z(1,np.uint32))
    return c

CODEV=[0,1234,0,41,0,12,0,1,0]
def encode(dev,c,p,config=CODEV):
    cb,kb,w,n,m,g=[p[k] for k in ('CB','KB','W','N','M','G')]
    def go(i,keys,**kw):return dev.launch(i,[c[k] for k in keys],config,code=True,**kw)
    return {'TB_CB_CRC':go(8,['payload','cb','crc_table'],blocks=cb,lmem=8),'LDPC_data_parity':go(9,['cb','code','tab'],work=cb*n*w),'LDPC_main_parity':go(10,['code','parity'],work=cb*4*w),'LDPC_remaining_parity':go(11,['code','parity','tab'],work=cb*m*w),'rate_match_scramble':go(12,['code','lut','bits'],work=(g+31)//32)}

def decode(dev,c,p,raw,config=CODEV):
    cb,n,z,g=[p[k] for k in ('CB','N','Z','G')]
    def go(i,keys,**kw):return dev.launch(i,[raw if k=='raw' else c[k] for k in keys],config,code=True,**kw)
    return {'descramble':go(13,['raw','lut','llr'],work=(g+31)//32),'rate_recovery':go(14,['llr','app','soft'],work=cb*n*z),'LDPC_decode':go(15,['app','msg','tab','hard','stat'],blocks=cb,lmem=dev.nt*4),'TB_CB_CRC':go(16,['hard','output','crc','crc_table'],blocks=1,lmem=cb*4)}

def _receive(dev,s,rx,seq,amps,obs,F,R,L,D,Q,T,diag,shrink,floor,estimator,pilot_beta,multiuser=False):
    def b(x):return s.enter_context(Buf(dev,x))
    def z(shape,t=np.complex64):return b(np.zeros(shape,t))
    assert estimator in ('linear','wfreq')
    fi=0 if estimator=='linear' else 8 if F//12>=8 and F//12%4==0 else 4
    if fi:assert F//12>=4
    V=[F,L,R,D,Q,T,int(diag),fi,int(multiuser)];ls=z((F//4,R,L));est=z((F,R,L));cov=z((R,R));ri=z((R,R));w=z((F,L,R));gain=z((F,L),np.float32);pr=z((F,L),np.float32);E=z((F,L,L));sym=z((D,F,L));llr=z((D,F,L,Q),np.float32)
    c={};go=lambda i,buf,n:dev.launch(i,buf,V,work=n)
    c['DMRS_OCC_LS']=dev.launch(2,[rx,seq,ls],V,[0.,0.,1/pilot_beta],work=F//4*R*L)
    if fi:
        tbl,shift,unshift=[b(a) for a in wfreq_tables(fi)];c['channel_interpolation']=dev.launch(3,[ls,est,rx,seq,tbl,shift,unshift],V,[0.,0.,np.sqrt(2)/pilot_beta],work=F*R*L)
    else:c['channel_interpolation']=go(3,[ls,est],F*R*L)
    c['noise_covariance']=dev.launch(4,[rx,obs,cov,ls,seq],V,[shrink,floor,pilot_beta],work=R*R)
    c['covariance_inverse']=go(5,[cov,ri],1)
    c['MMSE_coefficients']=go(6,[est,ri,w,gain,pr,E],F)
    extra={}
    if multiuser:
        assert L==2;extra={'llr_ue0':z((D,F,Q),np.float32),'llr_ue1':z((D,F,Q),np.float32)}
    c['equalization_LLR']=go(7,[rx,w,pr,amps,sym,llr,*extra.values()],D*F*L)
    return dict(ls=ls,est=est,cov=cov,ri=ri,w=w,gain=gain,precision=pr,E=E,sym=sym,llr=llr,**extra),c

def receive(dev,iq,pilot,layers,q,noise_obs=None,diag=False,shrink=.02,floor=1e-5,estimator='wfreq',pilot_beta=None):
    """Receiver IQ API, without the simulator's true channel or TX data."""
    iq=np.asarray(iq,np.complex64);pilot=np.asarray(pilot,np.complex64);D,F,R=iq.shape;D-=1;L=layers
    assert D>=1 and F%12==0 and pilot.shape==(F//2,) and 1<=L<=4 and L<=R<=8 and q in (2,4,6,8)
    T=0 if noise_obs is None else len(noise_obs);assert T==0 or (T>=R and np.asarray(noise_obs).shape==(T,R))
    pilot_beta=float(np.sqrt(2) if estimator=='wfreq' else 1.) if pilot_beta is None else float(pilot_beta);assert pilot_beta>0
    with ExitStack() as s:
        b=lambda x:s.enter_context(Buf(dev,x));rx,seq,amps,obs=[b(x) for x in (iq,pilot,qam(q),np.asarray(noise_obs,np.complex64) if T else np.zeros((1,R),np.complex64))]
        buf,cycles=_receive(dev,s,rx,seq,amps,obs,F,R,L,D,q,T,diag,shrink,floor,estimator,pilot_beta)
        return {**{k:v.read() for k,v in buf.items()},'cycles':cycles}

def run(dev,*,bits,pilot,h,noise,noise_obs,q,data_symbols,diag=False,shrink=.02,floor=1e-5,estimator='linear',pilot_beta=None,profile=None,payload=None,p=None):
    """TX map -> channel -> LS -> Rww -> MMSE -> LLR; optional native LDPC chain.

    H and added noise go ONLY into the controlled channel stage. The receiver
    sees the resulting IQ, known reference pilot sequence, and noise-only RE.
    """
    F,R,L=h.shape;D=data_symbols;G=D*F*L*q
    assert F%12==0 and 1<=L<=4 and L<=R<=8 and q in (2,4,6,8)
    assert pilot.shape==(F//2,) and noise.shape==(D+1,F,R)
    T=0 if noise_obs is None else len(noise_obs)
    assert T==0 or (T>=R and noise_obs.shape==(T,R))
    V=[F,L,R,D,q,T,int(diag)];pilot_beta=float(np.sqrt(2) if estimator=='wfreq' else 1.) if pilot_beta is None else float(pilot_beta);assert pilot_beta>0
    with ExitStack() as s:
        def b(x):return s.enter_context(Buf(dev,x))
        def z(shape,t=np.complex64):return b(np.full(shape,0,t))
        c=None;cycles={}
        if p is not None:
            assert p['G']==G and p['F']==F and p['LAYERS']==L and p['QM']==q
            c=coding_buffers(dev,s,p,profile,payload);cycles['encoding']=encode(dev,c,p);src=c['bits']
            code=c['code'].read();encoded=unpack(src.read(),G)
        else:
            assert len(bits)==G;src=b(pack(bits));code=None;encoded=bits
        seq,amps=b(pilot),b(qam(q));truth,awgn,obs=b(h),b(noise),b(noise_obs if T else np.zeros((1,R),np.complex64));tx=z((D+1,F,L));rx=z((D+1,F,R))
        go=lambda i,buf,sz,**kw: dev.launch(i,buf,V,work=sz,**kw)
        cycles['layer_mapping']=go(0,[src,seq,amps,tx],(D+1)*F*L,f=[0.,0.,pilot_beta])
        cycles['test_channel']=go(1,[tx,truth,awgn,rx],(D+1)*F*R)
        buf,rxcy=_receive(dev,s,rx,seq,amps,obs,F,R,L,D,q,T,diag,shrink,floor,estimator,pilot_beta);cycles.update(rxcy)
        result={name:b0.read() for name,b0 in dict(tx=tx,rx=rx,**buf).items()}
        result.update(cycles=cycles,bits=encoded,code=code,geometry=(dev.cores,dev.warps,dev.threads,dev.nt))
        if c is not None:
            cycles['decoding']=decode(dev,c,p,buf['llr']);result.update(decoded=c['output'].read(),crc=int(c['crc'].read()[0]),stats=c['stat'].read(),descrambled=c['llr'].read())
        return result

def run_multiuser(dev,case,profile,p,payloads,configs):
    """Two co-scheduled single-layer UEs, disjoint RNTIs and FD-OCC ports.

    Native encode, device interleave to the shared grid, native joint equalizer
    and per-UE LLR separation, then native per-UE LDPC/CRC in the same device.
    """
    h=case['h'];F,R,L=h.shape;D,Q=case['data_symbols'],case['q'];assert L==2 and p['LAYERS']==1 and p['G']==D*F*Q;pilot_beta=float(case.get('pilot_beta',np.sqrt(2) if case['estimator']=='wfreq' else 1.))
    with ExitStack() as s:
        def b(x):return s.enter_context(Buf(dev,x))
        def z(shape,t=np.complex64):return b(np.zeros(shape,t))
        users=[coding_buffers(dev,s,p,profile,pay) for pay in payloads];cy={};seq,amp,truth,noise,obs=[b(x) for x in (case['pilot'],qam(Q),h,case['noise'],np.zeros((1,R),np.complex64))];tx=z((D+1,F,L));rx=z((D+1,F,R))
        data=[];code=[]
        for i,(c,config) in enumerate(zip(users,configs)):
            cy[f'encoding_ue{i}']=encode(dev,c,p,config);data.append(unpack(c['bits'].read(),p['G']));code.append(c['code'].read())
        V=[F,L,R,D,Q,0,int(case['diag']),0,1]
        cy['layer_mapping']=dev.launch(0,[users[0]['bits'],seq,amp,tx,users[1]['bits']],V,[0.,0.,pilot_beta],work=(D+1)*F*L)
        cy['test_channel']=dev.launch(1,[tx,truth,noise,rx],V,work=(D+1)*F*R)
        buf,rxc=_receive(dev,s,rx,seq,amp,obs,F,R,L,D,Q,0,case['diag'],.02,1e-5,case['estimator'],pilot_beta,multiuser=True);cy.update(rxc)
        results={k:v.read() for k,v in dict(tx=tx,rx=rx,**buf).items()};decoded=[]
        for i,(c,config) in enumerate(zip(users,configs)):
            cy[f'decoding_ue{i}']=decode(dev,c,p,buf[f'llr_ue{i}'],config)
            decoded.append(dict(payload=c['output'].read(),crc=int(c['crc'].read()[0]),stats=c['stat'].read(),descrambled=c['llr'].read(),encoded=data[i],code=code[i]))
        # Only for independent host validation; never feeds the device TX or RX.
        combined=np.stack([x.reshape(-1,Q) for x in data],axis=1).reshape(-1)
        results.update(bits=combined,users=decoded,cycles=cy,geometry=(dev.cores,dev.warps,dev.threads,dev.nt));return results
