#!/usr/bin/env python3
"""Test native device results versus independent original-x86 and NumPy oracles."""
import argparse,ctypes as C,json,os
from pathlib import Path
import numpy as np
import backend as b
import official_model as official

def oai_random(seed):
    # Exactly recreate the default benchmark's xorshift32 array generation.
    x=seed or 1
    def rand():
        nonlocal x;x^=(x<<13)&0xffffffff;x^=x>>17;x^=(x<<5)&0xffffffff;return x
    rx=np.fromiter(((rand()&4095)-2048 for _ in range(4*14*2048*2)),np.int16).reshape(4,14,2048,2)
    h=np.fromiter(((rand()&4095)-2048 for _ in range(14*2048*2)),np.int16).reshape(14,2048,2)
    for _ in range(27600):rand()
    n0=np.fromiter((1024+(rand()&1023) for _ in range(106)),np.uint32).reshape(1,106)
    return rx[:1].copy(),h[:1][None].copy(),n0,np.zeros((2,1),np.uint32)

def check_oai(dev,ref,name,rx,h,n0,prev,kw,expected_seed=None,repeat=2):
    d=b.oai(dev,rx,h,n0,prev,**kw,repeat=repeat);v=np.array(d['config'],np.uint32)
    en=np.empty_like(d['energy']);ant=np.empty_like(d['ant']);res=np.empty_like(d['result']);ref.oai_reference(*(b.ptr(x) for x in (rx,h,n0,prev,v)),C.c_float(kw.get('gain',1.)),*(b.ptr(x) for x in (en,ant,res)))
    for key,actual,want in [('per-symbol and per-layer energy',d['energy'],en),('antenna power and noise',d['ant'],ant),('total CQI RSSI',d['result'],res)]:
        np.testing.assert_array_equal(actual,want,err_msg=name+' '+key)
    if expected_seed is not None:assert int(res[3])==127 and rx.shape==(1,14,2048,2) and kw['rb']==50
    row=dict(name=name,seed=expected_seed,config=kw,nrx=rx.shape[0],layers=h.shape[0],energies=len(en),global_values=dict(channel_power=int(np.uint32(res[0])),digital_power_db=int(res[1]),rssi_dbm=int(res[2]),wideband_cqi_db=int(res[3])),per_antenna=dict(channel_power=ant[0].tolist(),received_power=ant[1].tolist(),noise_power=ant[2].tolist()),cycles=d['cycles'],total_median_cycles=float(np.median(np.sum(d['cycles'],axis=1))))
    print('OAI_MEASURE '+json.dumps(row),flush=True);return row

def check_aerial(dev,name,nr,nl,rb,carrier_rb,start_rb,dmrs,nh,early,seed,zero=False,official_reference=False):
    rng=np.random.default_rng(seed);f=rb*12
    iq=(rng.normal(0,.5,(nr,14,carrier_rb*12,2))).astype(np.float16);h=rng.normal(0,.2,(nh,nl,nr,f,2)).astype(np.float32);ree=rng.uniform(.1,40,(nl,f)).astype(np.float32)
    if zero:iq.fill(0);h.fill(0);ree.fill(0)
    ndb,edb=-16.75,-12.25
    d=b.aerial(dev,iq,h,ree,start_rb=start_rb,dmrs_symbols=dmrs,early_dmrs=early,noise_db=ndb,early_noise_db=edb,repeat=2)
    # Compute direct global norms in FP64, independently of Vortex's tree and staging.
    p=np.sum(iq[:,dmrs,start_rb*12:start_rb*12+f].astype(np.float64)**2,axis=(2,3)).T;hp=np.sum(h.astype(np.float64)**2,axis=(3,4));prec=float(np.sum(ree.astype(np.float64)))
    with np.errstate(divide='ignore',invalid='ignore'):
        db=lambda x:10*np.log10(x);full=db(p);rsrp=db(hp.sum()/(f*nr*nh));rsrp0=db(hp[0].sum()/(f*nr));post=-db(prec/(f*nl));want=np.array([db(p.sum()/len(dmrs)),db(p[:early].sum()/early),rsrp,rsrp0,ndb,post,rsrp-ndb,-post,edb,rsrp0-edb])
    got=np.array(list(d['summary'].values()));np.testing.assert_allclose(d['full'],full,rtol=2e-6,atol=2e-4);np.testing.assert_allclose(got,want,rtol=2e-6,atol=2e-4)
    if official_reference:
        # Official full-slot and early-HARQ measurement reference, not CUDA's WITHOUT_FIRST_DMRS split pass.
        rssi,rssi_early,rssi_per_symbol=official.rssi(iq,start_rb,rb,dmrs,early)
        np.testing.assert_allclose(d['full'],rssi_per_symbol,rtol=0,atol=2e-4)
        np.testing.assert_allclose(got[:2],[rssi,rssi_early],rtol=0,atol=2e-4)
    e=np.r_[d['full'].ravel(),got];w=np.r_[full.ravel(),want];finite=np.isfinite(w);err=float(np.max(np.abs(e[finite]-w[finite]))) if finite.any() else 0.
    fmt=lambda x:float(x) if np.isfinite(x) else str(float(x))
    row=dict(name=name,rb=rb,start_rb=start_rb,nrx=nr,layers=nl,dmrs=dmrs,h_snapshots=nh,early_dmrs=early,summary={k:fmt(v) for k,v in d['summary'].items()},max_abs_error_db=err,cycles=d['cycles'],total_median_cycles=float(np.median(np.sum(d['cycles'],axis=1))))
    print('AERIAL_MEASURE '+json.dumps(row),flush=True);return row

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true');parser.add_argument('--aerial-only',action='store_true');args=parser.parse_args()
    source=official.provenance(['5GModel/nr_matlab/shared/measureRssi.m','5GModel/nr_matlab/pxsch/detPusch.m','cuPHY/test/pusch_rssi/test_pusch_rssi.cpp']) if args.aerial_only else None
    if source:print('AERIAL_REFERENCE '+json.dumps(source),flush=True)
    if not args.aerial_only:
        ref=C.CDLL(str(b.ROOT/'liboai_reference.so'));ref.oai_reference.argtypes=[b.P]*5+[C.c_float]+[b.P]*3;ref.oai_reference.restype=None
    dev=b.Device();o=[];a=[]
    try:
        kw=dict(start_rb=0,rb=50,start_sym=0,num_sym=13,dmrs_symbol=0,first_carrier=1412,n0_total=0,gain=1.)
        for seed in ([] if args.aerial_only else [20261022] if args.quick else [20261022,42,0]):o.append(check_oai(dev,ref,f'benchmark50-seed{seed}',*oai_random(seed),kw,seed,repeat=3))
        if not args.quick and not args.aerial_only:
            rng=np.random.default_rng(20261126)
            for name,nr,nl,rb,start,fs,nsy,dmrs,noise in [('wrap',2,2,50,35,1412,13,0,170000),('small-tail',1,1,1,0,2042,4,0,60000000),('accumulate',4,2,106,0,1412,13,5,900000),('full273',2,1,273,0,410,12,2,12345),('zero-channel',1,1,50,0,1412,13,0,12345),('wide-accumulation',1,1,50,0,1412,13,0,900000)]:
                fft=4096 if rb==273 else 2048;nrb=273 if rb==273 else 106
                rx=rng.integers(-2048,2048,(nr,14,fft,2),np.int16);h=rng.integers(-2048,2048,(nl,nr,fft,2),np.int16);n0=rng.integers(1024,2048,(nr,nrb),np.uint32);prev=rng.integers(1024,2048,(2,nr),np.uint32)
                if name=='zero-channel':h.fill(0)
                if name=='wide-accumulation':rx=rng.integers(-24000,24000,rx.shape,np.int16);n0=rng.integers(0x10000000,0x40000000,n0.shape,np.uint32)
                w=dict(start_rb=start,rb=rb,start_sym=0,num_sym=nsy,dmrs_symbol=dmrs,first_carrier=fs,n0_total=noise,gain=3.5)
                o.append(check_oai(dev,ref,name,rx,h,n0,prev,w))
        a.append(check_aerial(dev,'50RB-3DMRS-1Rx',1,1,50,106,0,[0,5,10],3,1,2,official_reference=args.aerial_only))
        if not args.quick:
            a.append(check_aerial(dev,'273RB-default-2Rx',2,1,273,273,0,[2],1,1,3,official_reference=args.aerial_only))
            a.append(check_aerial(dev,'multi-layer-measurement-only',4,2,51,106,12,[1,2,7,11],3,2,4,official_reference=args.aerial_only))
            a.append(check_aerial(dev,'zero-power',1,1,4,106,9,[0],1,1,5,True,official_reference=args.aerial_only))
        maps=Path('/proc/self/maps').read_text();assert 'libcuda.so' not in maps and 'libcudart.so' not in maps and 'libvortex' in maps
        out=dict(status='passed',backend=os.environ.get('VORTEX_DRIVER','simx'),hardware=dict(cores=dev.cores,warps=dev.warps,threads=dev.threads),oai=o,aerial=a)
        if source:out['aerial_reference']=source
        suffix='-aerial-only' if args.aerial_only else ''
        (b.ROOT/f'measurement-{out["backend"]}{suffix}.json').write_text(json.dumps(out,indent=2)+'\n');print('VORTEX_MEASUREMENT_PASSED!',flush=True)
    finally:dev.close()
if __name__=='__main__':main()
