"""Uplink polar configuration, native CRC/PC/encode/rate match/SCL decode."""
import json
from dataclasses import dataclass
import math
import numpy as np
from backend import ASSETS,check

SUBBLOCK=[0,1,2,4,3,5,6,7,8,16,9,17,10,18,11,19,12,20,13,21,14,22,15,23,24,25,26,28,27,29,30,31]

@dataclass
class PolarConfig:
    A:int;E:int;N:int;K:int;width:int;poly:int;types:np.ndarray;mapping:np.ndarray;initial:np.ndarray

def table():return json.loads((ASSETS/'polar_tables.json').read_text())

def channel_interleave(n):
    # Fill rows of a descending-width triangular matrix, read by columns.
    t=math.ceil((math.sqrt(8*n+1)-1)/2);x=[];k=0
    for i in range(t):
        r=[]
        for _ in range(t-i):r.append(k if k<n else None);k+=1
        x.append(r)
    out=[x[r][c] for c in range(t) for r in range(t-c) if x[r][c] is not None]
    assert sorted(out)==list(range(n));return out

def polar_config(A,E,channel_interleaver=True,width=None,nmax=10):
    """Per-codeblock configuration. Segmentation is done by the caller.

    For UCI the original cuPHY compCwTreeTypes reliability/forbidden/weight
    tables are used. Explicit widths allow CRC6 or CRC11 for segmented UCI.
    """
    width=(6 if A<=19 else 11) if width is None else width
    check(12<=A<=1706 and (width in (6,11) or (width==24 and nmax==9 and not channel_interleaver)) and 1<=E<=8192,'polar parameters');K=A+width
    ntemp=max(0,(E-1).bit_length()-1);pw=1<<ntemp
    n1=ntemp if 8*E<=9*pw and 16*K<=9*E else ntemp+1;n2=(K*8-1).bit_length();N=1<<max(5,min(n1,n2,nmax))
    npc=3 if width!=24 and 18<=K<=25 else 0;wm=int(npc>0 and E-K+3>192)
    check(K+npc<=min(E,N),'not enough transmitted/mother bits for payload+CRC+PC')
    t=table();rel=t['rel'][str(N)];forbidden=[];bs=N//32
    if E<N:
        nb,rem=divmod(N-E,bs)
        if 16*K<=7*E:
            f=t['forward'];forbidden=[(bs*(f[0][nb]-1),bs*f[1][nb]-1),(bs*(f[2][nb]-1),bs*(f[3][nb]-1)-1+rem)]
            q=3*N//4;lim=math.ceil(q-E/2) if E>=q else math.ceil(3*q/4-E/4);forbidden.append((0,lim-1))
        else:
            f=t['backward'];forbidden=[(bs*(f[0][nb]-1),bs*f[1][nb]-1),(bs*f[2][nb]-rem,bs*f[3][nb]-1)]
    best=[x for x in reversed(rel) if not any(a<=x<=b for a,b in forbidden)][:K+npc]
    check(len(best)==K+npc,'not enough available reliability positions')
    types=np.zeros(N,np.uint8)
    for i,k in enumerate(best):types[k]=2 if i>=K+wm else 1
    if wm:
        w=t['wm'][str(N)];pos=min(best[3:K],key=lambda x:w[x]);types[pos]=2
    assert (types==1).sum()==K and (types==2).sum()==npc
    sub=np.array([SUBBLOCK[i//bs]*bs+i%bs for i in range(N)],np.uint32);initial=np.zeros(N,np.float32)
    if E>=N:rm=sub[np.arange(E)%N]
    elif 16*K<=7*E:rm=sub[N-E:]
    else:rm=sub[:E];initial[sub[E:]]=1000.
    if channel_interleaver:rm=rm[channel_interleave(E)]
    return PolarConfig(A,E,N,K,width,{6:0x21,11:0x621,24:0xb2b117}[width],types,rm,initial)

def mother_encode(d,c,payload):
    x=np.asarray(payload);check(x.ndim==2 and x.shape[1]==c.A and len(x)>0 and np.all((x==0)|(x==1)),'polar payload bits');batch=len(x)
    v=(batch,c.N,c.A,c.E,1,c.width,c.poly)
    with d.buffers() as alloc:
        b=alloc(x.shape,np.uint8,x);t=alloc(c.N,np.uint8,c.types);o=alloc((batch,c.N),np.uint8);m=alloc(c.E,np.uint32,c.mapping);rm=alloc((batch,c.E),np.uint8)
        cy1=d.launch(7,[b,t,o],v,blocks=batch,lmem=c.N);cy2=d.launch(8,[o,m,rm],v,work=batch*c.E)
        return o.read().copy(),rm.read().copy(),[cy1,cy2]

def decode(d,c,llr,L=1):
    x=np.asarray(llr);check(x.ndim==2 and x.shape[1]==c.E and len(x)>0 and np.isfinite(x).all() and L in (1,2,4,8),'polar LLR/list size');batch=len(x)
    v=(batch,c.N,c.A,c.E,L,c.width,c.poly);lists=[[] for _ in range(c.N)]
    for i,k in enumerate(c.mapping):lists[k].append(i)
    offsets=np.cumsum([0]+list(map(len,lists)),dtype=np.uint32);indices=np.array([i for q in lists for i in q],np.uint32)
    with d.buffers() as alloc:
        src=alloc(x.shape,np.float32,x);off=alloc(c.N+1,np.uint32,offsets);idx=alloc(c.E,np.uint32,indices);ini=alloc(c.N,np.float32,c.initial);ch=alloc((batch,c.N),np.float32)
        cy1=d.launch(9,[src,off,idx,ini,ch],v,work=batch*c.N)
        t=alloc(c.N,np.uint8,c.types);alpha=alloc((batch,2*L,2*c.N),np.float32);beta=alloc((batch,2*L,2*c.N),np.uint8);u=alloc((batch,2*L,c.N),np.uint8);out=alloc((batch,c.A),np.uint8);s=alloc((batch,3),np.float32)
        cy2=d.launch(10,[ch,t,alpha,beta,u,out,s],v,work=batch)
        return out.read().copy(),s.read().copy(),ch.read().copy(),[cy1,cy2]

def segment_config(A,E):
    check(12<=A<=1706,'UCI segment length')
    nc=2 if (A>=360 and E>=1088) or A>=1013 else 1
    check(nc==1 or E%2==0,'segmented rate-matching length must be even')
    return polar_config((A+nc-1)//nc,E//nc,width=(6 if A<=19 else 11)),nc

def encode_segment(d,payload,E):
    u=np.asarray(payload);check(u.ndim==2 and len(u)>0,'segment payload');B,A=u.shape;c,nc=segment_config(A,E)
    if nc==2:
        x=np.empty((B,2,c.A),np.uint8);x[:,0,:]=np.pad(u[:,:A//2],((0,0),(A%2,0)));x[:,1,:]=u[:,A//2:];u=x.reshape(2*B,c.A)
    mother,rm,cycles=mother_encode(d,c,u);return mother,rm.reshape(B,E),cycles,c,nc

def decode_segment(d,llr,A,L=1):
    x=np.asarray(llr);check(x.ndim==2 and len(x)>0,'segment LLR dimensions');B,E=x.shape;c,nc=segment_config(A,E)
    out,stats,ch,cycles=decode(d,c,x.reshape(B*nc,c.E),L)
    if nc==2:out=out.reshape(B,2,c.A);out=np.concatenate((out[:,0,A%2:],out[:,1,:]),axis=1)
    return out,stats,cycles

def encode_reference(c,bits):
    """Independent matrix-free host encoder for the official leaf assignments."""
    p=list(map(int,bits));r=0;mask=(1<<c.width)-1
    for b in p:
        flag=((r>>(c.width-1))^b)&1;r=((r<<1)&mask)^(c.poly if flag else 0)
    p += [(r>>j)&1 for j in range(c.width-1,-1,-1)]
    u=np.zeros(c.N,np.uint8);q=[0]*5;k=0
    for i,v in enumerate(c.types):
        q=q[1:]+q[:1]
        if v==1:u[i]=p[k];k+=1;q[0]^=int(u[i])
        elif v==2:u[i]=q[0]
    # Tensor-product transform via the generator-matrix row subset relation,
    # rather than reusing the Vortex stage's indexing.
    o=np.array([sum(int(u[j]) for j in range(c.N) if (j&i)==i)&1 for i in range(c.N)],np.uint8)
    return o,o[c.mapping]
