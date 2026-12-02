"""Aerial rateMatchSeqLenTx + 38.212 UCI descriptor, CDM2 non-hopping PUSCH.

The configuration is host plan metadata; the multiplexing, Gold scrambling,
de-multiplexing, erasures and all coding execute in native Vortex kernels.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
import numpy as np

ACK_BETA=(1,2,2.5,3.125,4,5,6.25,8,10,12.625,15.875,20,31,50,80,126)
CSI_BETA=(1.125,1.25,1.375,1.625,1.75,2,2.25,2.5,2.875,3.125,3.5,4,5,6.25,8,10,12.625,15.875,20)
ALPHA=(.5,.65,.8,1.)
ERASURE=np.uint32(0xffffffff)
STREAMS=('sch','ack','csi1','csi2')
BITS=28;MASK=(1<<BITS)-1

def crc_len(a):return 0 if a<=11 else 6 if a<=19 else 11
def frac(x):return Fraction(str(x))

@dataclass(frozen=True)
class Geometry:
    rb:int; layers:int; qm:int; data:tuple=tuple(range(3,14));dmrs:tuple=(2,)
    @property
    def F(self):return 12*self.rb
    @property
    def nre(self):return self.F*len(self.data)
    @property
    def unit(self):return self.layers*self.qm
    @property
    def total(self):return self.nre*self.unit

def lengths(g,a,one,two,ksum,rate,*,alpha=3,beta_ack=7,beta_csi1=12,beta_csi2=14,data_present=True):
    """Port of rateMatchSeqLenTx.m, CDM2, no hopping/PTRS; beta values FAPI indices."""
    assert 0<=a<=1706 and 0<=one<=1706 and 0<=two<=1706 and (not two or one>0)
    assert 0<=alpha<len(ALPHA) and 0<=beta_ack<len(ACK_BETA) and 0<=beta_csi1<len(CSI_BETA) and 0<=beta_csi2<len(CSI_BETA)
    assert g.rb>0 and g.layers>0 and g.qm in (2,4,6,8) and g.data and g.dmrs and sorted(g.data)==list(g.data) and not set(g.data)&set(g.dmrs)
    m=g.nre;after=g.F*sum(t>min(g.dmrs) for t in g.data);assert after>0
    cap=ceil(frac(ALPHA[alpha])*m);cap_ack=ceil(frac(ALPHA[alpha])*after)
    assert (ksum>0 if data_present else rate>0)
    def first(k,beta):
        return ceil(Fraction(k+crc_len(k))*frac(beta)*(Fraction(m,ksum) if data_present else 1/(frac(rate)*g.qm)))
    h=min(first(a,ACK_BETA[beta_ack]),cap_ack);r=min(first(2,ACK_BETA[beta_ack]),cap_ack) if a<=2 else 0
    ack1=h if a>2 else r;ack2=h if a>2 else 0
    c1=min(first(one,CSI_BETA[beta_csi1]),cap-ack1) if data_present and one else (min(first(one,CSI_BETA[beta_csi1]),m-ack1) if one and two else m-ack1 if one else 0)
    c2=min(first(two,CSI_BETA[beta_csi2]),cap-ack2-c1) if data_present and two else m-ack2-c1 if two else 0
    sch=m-(h if a>2 else 0)-c1-c2 if data_present else 0
    assert min(h,r,c1,c2,sch)>=0 and (not data_present or sch>0) and (not a or h>0) and (not one or c1>0) and (not two or c2>0)
    return dict(ack=h*g.unit,reserved=r*g.unit,csi1=c1*g.unit,csi2=c2*g.unit,sch=sch*g.unit)

def _pick_lists(g,n,allowed,begin=0):
    """MATLAB TX algorithm: stride in each sorted set of available RE."""
    out=[]
    for sym in range(begin,len(g.data)):
        if not n:break
        pool=allowed[sym];count=min(n,len(pool))
        if count:
            stride=len(pool)//count;out.extend(sym*g.F+pool[j*stride] for j in range(count));n-=count
    assert n==0,'UCI allocation exceeds available resources'
    return np.array(out,np.int64)

def resource_lists(g,a,lens):
    u=g.unit;assert all(v%u==0 for v in lens.values());start=next(i for i,s in enumerate(g.data) if s>min(g.dmrs))
    allpool=[list(range(g.F)) for _ in g.data];avail=[p.copy() for p in allpool]
    def per_sym(re):return [set((re[re//g.F==i]%g.F).tolist()) for i in range(len(g.data))]
    def remove(re):
        for i,s in enumerate(per_sym(re)):avail[i]=[x for x in avail[i] if x not in s]
    reserved=_pick_lists(g,lens['reserved']//u,allpool,start);res=per_sym(reserved)
    if a>2:
        ack=_pick_lists(g,lens['ack']//u,avail,start);remove(ack)
    else:ack=_pick_lists(g,lens['ack']//u,[sorted(x) for x in res],start)
    c1=_pick_lists(g,lens['csi1']//u,[[x for x in p if x not in res[i]] for i,p in enumerate(avail)]);remove(c1)
    c2=_pick_lists(g,lens['csi2']//u,avail);remove(c2)
    sch=np.array([i*g.F+k for i,p in enumerate(avail) for k in p],np.int64) if lens['sch'] else np.array([],np.int64)
    assert len(sch)*u==lens['sch']
    return dict(sch=sch,ack=ack,csi1=c1,csi2=c2,reserved=reserved)

def resource_descriptor(g,a,lens):
    """Independent RX calculation using grid masks + cumulative compact index.

    Follows compute_uciOnPuschMux_descriptor.m's reserved/ACK/CSI1/CSI2
    sub-grid stride and remaining-capacity updates rather than mutating lists.
    """
    n=len(g.data);u=g.unit;shape=(n,g.F);free=np.ones(shape,bool);start=next(i for i,s in enumerate(g.data) if s>min(g.dmrs))
    def allocate(mask,bits,from_sym=0):
        dst=np.zeros(shape,bool);des=[];used=0
        for s in range(n):
            cap=int(mask[s].sum());count=min(cap,(bits-used)//u) if s>=from_sym else 0;stride=cap//count if count else 0
            des.append((count,stride,used));rank=np.cumsum(mask[s])-1
            if count:dst[s]=mask[s]&(rank%stride==0)&(rank//stride<count);used+=count*u
        assert used==bits
        return dst,des
    reserved,rd=allocate(free,lens['reserved'],start)
    if a>2:ack,ad=allocate(free,lens['ack'],start);free&=~ack
    else:ack,ad=allocate(reserved,lens['ack'],start)
    c1,d1=allocate(free&~reserved,lens['csi1']);free&=~c1
    c2,d2=allocate(free,lens['csi2']);free&=~c2
    sd=[];off=0
    if not lens['sch']:free[:]=False
    for s in range(n):
        ct=int(free[s].sum());sd.append((ct,1,off));off+=ct*u
    assert off==lens['sch']
    pos={k:np.flatnonzero(x.reshape(-1)) for k,x in [('sch',free),('ack',ack),('csi1',c1),('csi2',c2),('reserved',reserved)]}
    return pos,dict(sch=sd,ack=ad,csi1=d1,csi2=d2,reserved=rd)

def make_plan(g,a,lens):
    tx=resource_lists(g,a,lens);rx,desc=resource_descriptor(g,a,lens)
    for k in tx:np.testing.assert_array_equal(tx[k],rx[k])
    def bitpos(re):return (re[:,None]*g.unit+np.arange(g.unit)[None,:]).reshape(-1).astype(np.uint32)
    bp={k:bitpos(tx[k]) for k in STREAMS};mapping=np.full(g.total,4<<BITS,np.uint32);inv={k:bitpos(rx[k]) for k in STREAMS}
    for k in ('sch','csi1','csi2','ack'):
        id=STREAMS.index(k);assert len(bp[k])==lens[k];mapping[bp[k]]=(id<<BITS)|np.arange(len(bp[k]),dtype=np.uint32)
    ackpos=bitpos(rx['ack'])
    for k in STREAMS:
        index=inv[k];assert len(index)==lens[k];overlap=np.isin(index,ackpos) if a<=2 and k in ('sch','csi2') else np.zeros(len(index),bool);inv[k]=np.where(overlap,ERASURE,index).astype(np.uint32)
        assert np.array_equal(~overlap,(mapping[index]>>BITS)==STREAMS.index(k))
    assert np.count_nonzero(inv['ack']==ERASURE)==0 and np.count_nonzero(inv['csi1']==ERASURE)==0
    if a>2:assert all(not np.any(v==ERASURE) for v in inv.values())
    return dict(tx=mapping,rx=inv,positions=bp,descriptor=desc,lengths=lens,erased={k:int(np.count_nonzero(v==ERASURE)) for k,v in inv.items()},reserved=tx['reserved'])

def csi2_index(bits,fields):
    x=0
    for off,size in fields:
        for b in bits[off:off+size]:x=(x<<1)|int(b)
    return x

def spec(rb,mcs,layers,ack,csi1,csi2,**kw):
    return dict(rb=rb,mcs=mcs,layers=layers,ack=ack,csi1=csi1,csi2=csi2,alpha=3,beta_ack=7,beta_csi1=12,beta_csi2=14,data_present=True,**kw)

CASES={
    'ack1-data':spec(25,14,1,1,0,0),
    'ack1-csi':spec(25,14,1,1,8,16),
    'ack2-dynamic':spec(25,14,2,2,18,24,dynamic=True,field_index=5),
    'ack2-dynamic-alt':spec(25,14,2,2,18,16,dynamic=True,field_index=2),
    'long-ack':spec(12,9,2,5,14,0),
    'polar-ack':spec(12,9,2,18,0,0),
    'ack0-csi':spec(12,9,1,0,1,24),
    'four-layer':spec(12,14,4,1,8,16),
    'uci-only':dict(spec(4,9,1,2,8,20),data_present=False),
    'uci-only-segmented':dict(spec(12,9,1,2,8,361),data_present=False),
    'rtl':spec(4,9,1,1,5,0),
    'rtl-dynamic':dict(spec(4,2,1,2,12,16,dynamic=True,field_index=2),beta_ack=1,beta_csi1=0,beta_csi2=0),
}
FIELDS=((1,2),(7,1));CSI2_TABLE=(12,14,16,18,20,24,28,32)
def from_profile(p,s):
    g=Geometry(p['RB'],p['LAYERS'],p['QM']);opts={k:s[k] for k in ('alpha','beta_ack','beta_csi1','beta_csi2','data_present')};kw=dict(ksum=p['CB']*p['K'],rate=p['RATE10']/10240,**opts)
    return g,kw,lengths(g,s['ack'],s['csi1'],s['csi2'],**kw)
