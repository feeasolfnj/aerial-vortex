#!/usr/bin/env python3
import json
from pathlib import Path
import os
import numpy as np
from backend import Device,ROOT
from downlink import pdcch,ssb,dl_params,pbch_payload
from geometry import gold_reference


def dl_ref(x,E,rnti,dc):
    c,p=dl_params(len(x),E);bits=([1]*24 if dc else [])+list(map(int,x));div=int(''.join(map(str,bits)),2)<<24;poly=0x1b2b117
    while div.bit_length()>24:div^=poly<<(div.bit_length()-25)
    raw=list(map(int,x))+[(div^rnti)>>i&1 for i in range(23,-1,-1)]
    u=[raw[int(q)] if q!=0xffffffff else 0 for q in p];z=np.array([sum(u[j] for j in range(c.N) if j&i==i)&1 for i in range(c.N)],np.uint8)
    return z,z[c.mapping]

def reference_grid(orig,entries,tx,seeds,offsets,beta,dmrs_beta):
    f=orig.copy().ravel();n=orig.shape[1]
    gl=[gold_reference(int(s),int(o)*32+max(x[2]+2 for x in entries if x[1]==i)) for i,(s,o) in enumerate(zip(seeds,offsets))]
    for out,row,bit,src in entries:
        j=bit+offsets[row]*32;a,b=gl[row][j:j+2];p=dmrs_beta
        if src!=0xffffffff:a^=int(tx[src]);b^=int(tx[src+1]);p=beta
        f[out]=p/np.sqrt(2)*complex(1-2*a,1-2*b)
    return f.reshape(14,n)

def seq127(initial,shift):
    x=list(initial)
    for i in range(120):x.append(x[i+shift]^x[i])
    return np.array(x)

def main():
    rng=np.random.default_rng(202611252);dev=Device();rows=[]
    try:
        for level,n_sym,b,r,shift,groups,cce in ((1,1,6,0,0,[0,1,3,4],1),(4,2,2,2,3,[0,2,3,5,6,8],4),(8,3,3,3,7,[0,1,3,4,5,7],0),(16,2,6,0,0,list(range(10)),0)):
            p=rng.integers(0,2,40,np.uint8);g=np.zeros((14,1272),np.complex64);g[-1]=.25-.1j;kw=dict(groups=groups,start_rb=3,start_sym=1,n_sym=n_sym,level=level,cce=cce,slot=3,dmrs_id=41,crc_rnti=1234,data_rnti=1245,bundle_size=b,interleaver_size=r,shift=shift,coreset_type=1,beta=.7,dmrs_beta=1.2)
            a=pdcch(dev,p,g,**kw);m,t=dl_ref(p,108*level,kw['crc_rnti'],True);np.testing.assert_array_equal(a['code'],m);np.testing.assert_array_equal(a['tx'],t)
            ref=reference_grid(g,a['entries'],t,a['seeds'],[0]*len(a['seeds']),kw['beta'],kw['dmrs_beta']);np.testing.assert_allclose(a['grid'],ref,atol=2e-7,rtol=2e-6)
            assert len(a['entries'])==72*level
            row=dict(channel='PDCCH',level=level,symbols=n_sym,interleaver=r,cycles=a['cycles'],mapped_re=len(a['entries']));rows.append(row);print('DL '+json.dumps(row),flush=True)
        for nid,lmax,block,nhf in ((0,4,3,1),(1007,8,7,0),(421,64,56,1)):
            g=np.zeros((14,1272),np.complex64);g[-1,:]=.11+.07j
            kw=dict(sfn=1001,nhf=nhf,block=block,lmax=lmax,kssb=19,nid=nid,f0=120,t0=4,beta_pss=.7,beta_sss=.9);a=ssb(dev,0xcc81ab,g,**kw);m,t=dl_ref(a['payload'],864,0,False);np.testing.assert_array_equal(a['code'],m);np.testing.assert_array_equal(a['tx'],t)
            ref=reference_grid(g,a['entries'],t,a['seeds'],a['offset'],kw['beta_sss'],kw['beta_sss']);p=seq127([0,1,1,0,1,1,1],4);x0=seq127([1,0,0,0,0,0,0],4);x1=seq127([1,0,0,0,0,0,0],1);i=np.arange(127);nid1,nid2=divmod(nid,3);m0=nid1//112*15+5*nid2;m1=nid1%112
            ref[kw['t0'],kw['f0']+56:kw['f0']+183]=kw['beta_pss']*(1-2*p[(i+43*nid2)%127]);ref[kw['t0']+2,kw['f0']+56:kw['f0']+183]=kw['beta_sss']*(1-2*x0[(i+m0)%127])*(1-2*x1[(i+m1)%127]);np.testing.assert_allclose(a['grid'],ref,atol=2e-7,rtol=2e-6)
            row=dict(channel='SSB',nid=nid,Lmax=lmax,block=block,cycles=a['cycles'],mapped_re=830);rows.append(row);print('DL '+json.dumps(row),flush=True)
        libs=Path('/proc/self/maps').read_text();assert 'libcuda.so' not in libs and 'libcudart.so' not in libs and 'libvortex' in libs
        result=dict(status='passed',driver=os.environ.get('VORTEX_DRIVER'),rows=rows);(ROOT/('downlink-'+str(result['driver'])+'.json')).write_text(json.dumps(result,indent=2)+'\n');print('VORTEX_DOWNLINK_PASSED!',flush=True)
    finally:dev.close()

if __name__=='__main__':main()
