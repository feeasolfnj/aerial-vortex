#!/usr/bin/env python3
"""Independent polar encoding/SC-list correctness tests, simulated device cycles."""
import json
import os
from pathlib import Path
import numpy as np
from backend import Device,ROOT
from polar import polar_config,mother_encode,decode,encode_reference,encode_segment,decode_segment


def reference_list(c,rx,L):
    """Slow recursive LLR oracle, recomputing transforms of prior decisions."""
    def transform(x):
        a=x.copy();n=len(a);s=1
        while s<n:
            for j in range(0,n,2*s):a[j:j+s]^=a[j+s:j+2*s]
            s*=2
        return a
    def bit_llr(a,u,phi):
        if len(a)==1:return float(a[0])
        h=len(a)//2;x,y=a[:h],a[h:]
        if phi<h:return bit_llr(np.where((x<0)!=(y<0),-1.,1.)*np.minimum(np.abs(x),np.abs(y)),u[:h],phi)
        return bit_llr(y+(1.-2.*transform(u[:h]))*x,u[h:],phi-h)
    def crc(x):
        r=0;mask=(1<<c.width)-1
        for b in x:
            f=((r>>(c.width-1))^int(b))&1;r=((r<<1)&mask)^(c.poly if f else 0)
        return r
    paths=[(0.,np.zeros(c.N,np.uint8),[0]*5)]
    for phi,t in enumerate(c.types):
        new=[]
        for score,u,pc in paths:
            pc=pc[1:]+pc[:1];ll=bit_llr(rx,u,phi);choices=(0,1) if t==1 else (pc[0] if t==2 else 0,)
            for b in choices:
                w=u.copy();w[phi]=b;q=pc.copy()
                if t==1:q[0]^=b
                new.append((score+(abs(ll) if (ll<0)!=bool(b) else 0),w,q))
        paths=sorted(new,key=lambda a:a[0])[:L]
    valid=[p for p in paths if crc(p[1][c.types==1])==0];best=min(valid or paths,key=lambda x:x[0]);return best[1][c.types==1][:c.A],bool(valid),best[0]


def main():
    rng=np.random.default_rng(261125);d=Device();rows=[]
    try:
        for A,E,L in ((12,64,8),(12,230,4),(32,100,4),(32,80,2),(20,400,1),(500,1000,1)):
            c=polar_config(A,E);batch=2 if A<100 else 1;x=rng.integers(0,2,(batch,A),np.uint8);mother,tx,ec=mother_encode(d,c,x)
            for i in range(batch):m,r=encode_reference(c,x[i]);np.testing.assert_array_equal(m,mother[i]);np.testing.assert_array_equal(r,tx[i])
            ll=(1-2*tx.astype(np.float32))*6.;out,stat,ch,dc=decode(d,c,ll,L);np.testing.assert_array_equal(x,out);assert np.all(stat[:,0]==1)
            ref=np.broadcast_to(c.initial,ch.shape).copy()
            for j,k in enumerate(c.mapping):ref[:,k]+=ll[:,j]
            np.testing.assert_allclose(ref,ch,rtol=0,atol=0)
            if A==32 and E==100:
                noisy=(1-2*tx.astype(np.float32))+rng.normal(0,1.25,tx.shape).astype(np.float32)
                for ls in (1,2,4,8):
                    u,s,h,_=decode(d,c,noisy[:1],ls);r,ok,score=reference_list(c,h[0],ls)
                    np.testing.assert_array_equal(u[0],r);assert bool(s[0,0])==ok;np.testing.assert_allclose(s[0,1],score,atol=1e-4)
            row=dict(A=A,E=E,N=c.N,list=L,batch=batch,pc=int((c.types==2).sum()),encoding_cycles=ec,decoding_cycles=dc);rows.append(row);print('POLAR '+json.dumps(row),flush=True)
        A,E=361,1120;x=rng.integers(0,2,(1,A),np.uint8);m,t,ec,c,nc=encode_segment(d,x,E);assert nc==2 and m.shape==(2,c.N)
        out,stat,dc=decode_segment(d,(1-2*t.astype(np.float32))*7,A,L=1);np.testing.assert_array_equal(out,x);assert np.all(stat[:,0]==1)
        rows.append(dict(A=A,E=E,N=c.N,segments=nc,list=1,encoding_cycles=ec,decoding_cycles=dc));print('POLAR segmented odd payload PASS',flush=True)
        libs=Path('/proc/self/maps').read_text();assert 'libcuda.so' not in libs and 'libcudart.so' not in libs and 'libvortex' in libs
        result=dict(status='passed',driver=os.environ.get('VORTEX_DRIVER'),cores=d.cores,warps=d.warps,threads=d.threads,rows=rows)
        (ROOT/('polar-'+str(result['driver'])+'.json')).write_text(json.dumps(result,indent=2)+'\n');print('VORTEX_POLAR_PASSED!',flush=True)
    finally:d.close()

if __name__=='__main__':main()
