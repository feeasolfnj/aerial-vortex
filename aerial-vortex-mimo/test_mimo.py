#!/usr/bin/env python3
"""Independent FP64 NumPy matrix/LS references and native codeword regressions."""
import argparse,json,os,re,time,hashlib,importlib.util
from pathlib import Path
import numpy as np
from backend import ROOT,Device,run,qam,receive,wfreq_tables,run_multiuser,CODEV

SDK=Path(os.environ.get('AERIAL_SDK',str(Path.home() / 'aerial-cuda-accelerated-ran')))
HERE=Path(__file__).resolve().parent
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def gold(c,n):
    # Independent direct recurrence, no device LUT or CUDA.
    a=np.zeros(1600+n+31,np.uint8);b=np.zeros_like(a);a[0]=1;b[:31]=[(c>>j)&1 for j in range(31)]
    for t in range(1600+n):a[t+31]=a[t+3]^a[t];b[t+31]=b[t+3]^b[t+2]^b[t+1]^b[t]
    return a[1600:1600+n]^b[1600:1600+n]
def pilot_seq(f):
    ci=(1<<17)*3*(2*41+1)+2*41;v=1-2*gold(ci&0x7fffffff,f).reshape(-1,2).astype(np.float32)
    return ((v[:,0]+1j*v[:,1])/np.sqrt(2)).astype(np.complex64)
def complex_noise(rng,shape,cov):
    v=(rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2);return (v@np.linalg.cholesky(cov).T).astype(np.complex64)
def fixture(rb,l,r,q,snr,selective,seed,rank_deficient=False,diag=False):
    rng=np.random.default_rng(seed);f=12*rb;d=11
    def mat(shape):return (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2)
    a,_=np.linalg.qr(mat((r,l)));mix=np.eye(l)+.22*mat((l,l))/np.sqrt(l);h0=a@mix
    if rank_deficient:h0[:,1]=h0[:,0]*.999
    h=np.repeat(h0[None],f,axis=0)
    if selective:h+=.09*mat((r,l))[None]/np.sqrt(r)*np.exp(-2j*np.pi*np.arange(f)[:,None,None]/2048)
    ii=np.arange(r);delta=ii[:,None]-ii[None,:];cov=10**(-snr/10)*(.35**np.abs(delta))*np.exp(1j*.51*delta)
    if diag:cov=np.diag(np.diag(cov).real)
    noise=complex_noise(rng,(d+1,f,r),cov);obs=complex_noise(rng,(512,r),cov) if l>2 else None
    bits=rng.integers(0,2,d*f*l*q,dtype=np.uint8)
    return dict(bits=bits,pilot=pilot_seq(f),h=h.astype(np.complex64),noise=noise,noise_obs=obs,q=q,data_symbols=d,diag=diag)

def reference(case,bits):
    h=case['h'].astype(np.complex128);f,r,l=h.shape;q=case['q'];d=case['data_symbols'];seq=case['pilot'].astype(np.complex128)
    # Construct the standard layer grid independently.
    p=np.zeros((f,l),np.complex128);beta=float(case.get('pilot_beta',np.sqrt(2) if case.get('estimator')=='wfreq' else 1.))
    for port in range(l):
        p[port//2::2,port]=beta*seq*((-1.)**(np.arange(f//2)*(port%2)))
    amp=qam(q).astype(np.float64);b=bits.reshape(d,f,l,q);u=(b[...,::2]*(1<<np.arange(q//2))).sum(-1);v=(b[...,1::2]*(1<<np.arange(q//2))).sum(-1)
    x=np.concatenate((p[None],amp[u]+1j*amp[v]),axis=0)
    y=np.einsum('krl,skl->skr',h,x)+case['noise']
    # Solve each pilot group's full four-tone LS problem, independent of the kernel's pair formulas.
    ls=np.stack([np.linalg.lstsq(p[k:k+4],y[0,k:k+4],rcond=None)[0].T for k in range(0,f,4)])
    est=np.empty((f,r,l),np.complex128);axis=np.arange(f)
    if case.get('estimator')=='wfreq':
        rb=f//12;fi=8 if rb>=8 and rb%4==0 else 4;ni=fi*6;fo=fi//2;w,sh,un=wfreq_tables(fi);w=w.astype(np.float64);sh=sh.astype(np.complex128);un=un.astype(np.complex128)
        count=(rb+fo-1)//fo
        for block in range(count):
            lo=block*ni;hi=min(lo+ni,f);start=0 if block==0 else rb-fi if block==count-1 else block*fo-fo//2
            filt=1 if block==0 else 2 if block==count-1 else 0;offs=0 if block==0 else ni if block==count-1 else ni//2
            tones=np.arange(start*6,start*6+ni);cols=np.arange(hi-lo)+(12 if fi==4 and rb%2 and block==count-1 else 0)
            for port in range(l):
                grid=port//2;j=cols+1-grid;occ=(-1.)**(np.arange(ni)*(port%2))
                inp=y[0,2*tones+grid]*((seq[tones].conj()*sh*occ)[:,None]);mat=w[filt][:,j].T
                est[lo:hi,:,port]=(mat@inp)*un[offs+j,None]*(np.sqrt(2)/beta)
    else:
        for i in range(r):
            for k in range(l):
                centers=4*np.arange(f//4)+1+k//2;z=ls[:,i,k];est[:,i,k]=np.interp(axis,centers,z.real)+1j*np.interp(axis,centers,z.imag)
    if case['noise_obs'] is None and l>2:
        pred=np.empty((f,r),np.complex128);weights=np.empty(f,np.float64)
        for jj in range(f//4):
            indices=[z for z in (jj-1,jj+1) if 0<=z<f//4];avg=ls[indices].mean(0)
            pred[4*jj:4*jj+4]=p[4*jj:4*jj+4]@avg.T
            for t in range(4):weights[4*jj+t]=1/(1+min(2,l-2*(t%2))/(2*len(indices)))
        obs=(y[0]-pred)*np.sqrt(weights[:,None])
    else:obs=case['noise_obs'] if case['noise_obs'] is not None else y[0,1::2]
    obs=obs.astype(np.complex128);cov=obs.T@obs.conj()/len(obs);diag=np.diag(np.diag(cov));cov=diag+(cov-diag)*(0 if case['diag'] else .98)+np.eye(r)*1e-5
    Ri=np.linalg.inv(cov);B=est.conj().transpose(0,2,1)@Ri;E=np.linalg.inv(np.eye(l)+B@est)
    ree=np.maximum(np.diagonal(E,axis1=1,axis2=2).real,1e-7);gain=np.maximum(1-ree,0);lam=np.minimum(10,1/np.maximum(1-ree,1e-30));precision=np.minimum(10000,1/(lam*ree));w=(E@B)*lam[:,:,None]
    z=np.einsum('klr,skr->skl',w,y[1:]);llr=np.empty((d,f,l,q),np.float64)
    # Vectorized full axis constellation distances and independent minima.
    for a,coord in enumerate((z.real,z.imag)):
        dist=(coord[...,None]-amp)**2
        for k in range(q//2):
            mask=((np.arange(len(amp))>>k)&1).astype(bool);llr[...,2*k+a]=(dist[...,mask].min(-1)-dist[...,~mask].min(-1))*precision[None]
    return dict(tx=x,rx=y,ls=ls,est=est,cov=cov,ri=Ri,w=w,gain=gain,precision=precision,E=E,sym=z,llr=llr)

def compare(name,case,ret,threshold=2e-4):
    ref=reference(case,ret['bits']);metrics={}
    for k in ref:
        a,b=ret[k],ref[k];assert np.all(np.isfinite(a)),k
        d=np.abs(a-b);mx=float(np.max(d));rel=mx/max(float(np.max(np.abs(b))),1e-12)
        metrics[k]=dict(max_abs=mx,normalized_max=rel)
        assert rel<threshold,(name,k,mx,rel,threshold)
    eq=ret['llr'].reshape(-1);expected=ref['llr'].reshape(-1);n=int(np.count_nonzero((eq<0)!=(expected<0)));assert n==0,(name,'independent hard signs',n)
    bits=ret['bits'];raw_errors=int(np.count_nonzero((eq<0)!=bits));nmse=float(np.sum(np.abs(ret['est']-case['h'])**2)/np.sum(np.abs(case['h'])**2));assert np.isfinite(nmse)
    return dict(name=name,estimator=case.get('estimator','linear'),pilot_beta=float(case.get('pilot_beta',np.sqrt(2) if case.get('estimator')=='wfreq' else 1.)),noise_estimator='auxiliary' if case['noise_obs'] is not None else 'DMRS_leave_one_pair_out' if case['h'].shape[-1]>2 else 'unused_CDM',layers=case['h'].shape[-1],rx_antennas=case['h'].shape[1],rb=case['h'].shape[0]//12,q=case['q'],llr_count=len(eq),reference_sign_errors=n,raw_bit_errors=raw_errors,raw_ber=raw_errors/len(eq),channel_nmse=nmse,errors=metrics,cycles=ret['cycles'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--quick',action='store_true');ap.add_argument('--profile');ap.add_argument('--multiuser',action='store_true');ap.add_argument('--case',action='append');ap.add_argument('--estimator',choices=['linear','wfreq'],default='linear');ap.add_argument('--receiver-check',action='store_true');ap.add_argument('--dmrs-residual',action='store_true');args=ap.parse_args();start=time.monotonic();driver=os.environ.get('VORTEX_DRIVER','simx');rows=[]
    if args.multiuser:
        assert args.profile;path=ROOT/args.profile;p=json.loads((path/'manifest.json').read_text())['profile'];assert p['LAYERS']==1
        case=fixture(p['RB'],2,4,p['QM'],30,True,2026112609);case['estimator']=args.estimator;payloads=[np.fromfile(path/('reference-payload'+s+'.bin'),np.uint8) for s in ('','-ue1')];assert not np.array_equal(*payloads)
        configs=[CODEV.copy(),CODEV.copy()];configs[1][1]=5678
        with Device(path) as dev:
            ret=run_multiuser(dev,case,path,p,payloads,configs);row=compare('2-UE-MU-MIMO',case,ret);users=[]
            for i,(u,ss) in enumerate(zip(ret['users'],('','-ue1'))):
                assert np.array_equal(ret[f'llr_ue{i}'],ret['llr'][:,:,i,:])
                assert np.array_equal(u['code'],np.fromfile(path/('reference-code'+ss+'.bin'),'<u4')) and np.array_equal(u['encoded'],np.fromfile(path/('reference-scrambled'+ss+'.bin'),np.uint8))
                hard=int(np.count_nonzero((u['descrambled']<0)!=np.fromfile(path/('reference-rm'+ss+'.bin'),np.uint8)));assert u['crc']==0 and np.array_equal(u['payload'],payloads[i]),(i,u['crc'],hard,u['stats'])
                users.append(dict(rnti=configs[i][1],port=i,payload_bytes=len(payloads[i]),payload_errors=0,crc=u['crc'],iterations=u['stats'][::2].tolist(),syndrome=u['stats'][1::2].tolist(),descrambled_hard_errors=hard,codeword_exact=True))
            row.update(users=users,profile=p);rows.append(row);geom=ret['geometry'];print('MU-MIMO PASS',users,flush=True)
    elif args.profile:
        path=ROOT/args.profile;p=json.loads((path/'manifest.json').read_text())['profile'];l=p['LAYERS'];r=4 if l==2 else 8
        case=fixture(p['RB'],l,r,p['QM'],30,True,2026112602);case['estimator']=args.estimator;payload=np.fromfile(path/'reference-payload.bin',np.uint8)
        if args.dmrs_residual:case['noise_obs']=None
        with Device(path) as dev:
            ret=run(dev,**case,profile=path,payload=payload,p=p);row=compare(args.profile,case,ret)
            assert np.array_equal(ret['code'],np.fromfile(path/'reference-code.bin','<u4'))
            assert np.array_equal(ret['bits'],np.fromfile(path/'reference-scrambled.bin',np.uint8))
            expected=np.fromfile(path/'reference-rm.bin',np.uint8);hard=int(np.count_nonzero((ret['descrambled']<0)!=expected));assert ret['crc']==0 and np.array_equal(ret['decoded'],payload),(ret['crc'],np.count_nonzero(ret['decoded']!=payload),hard,ret['stats'])
            row.update(payload_bytes=len(payload),payload_errors=0,crc=ret['crc'],iterations=ret['stats'][::2].tolist(),syndrome=ret['stats'][1::2].tolist(),descrambled_hard_errors=hard,codeword_exact=True,profile=p);rows.append(row);geom=ret['geometry'];print('TB PASS',args.profile,args.estimator,'bytes',len(payload),'hard errors',hard,'CRC',ret['crc'],'iterations',row['iterations'],flush=True)
    else:
        cfgs=[('2x2',4,2,2,4,26,False,False,False)] if args.quick else [
            ('1x2',4,1,2,2,22,False,False,True),('2x2',4,2,2,4,26,False,False,False),('2x4',25,2,4,4,26,True,False,False),
            ('3x4',4,3,4,6,30,False,False,False),('4x4',4,4,4,2,26,False,False,False),('4x8',12,4,8,6,30,True,False,False),
            ('rank_near_degenerate',4,2,4,4,20,False,True,False),('2x4_256QAM',4,2,4,8,34,False,False,False)]
        with Device() as dev:
            for i,(name,rb,l,r,q,snr,sel,weak,diag) in enumerate(cfgs):
                if args.case and name not in args.case:continue
                case=fixture(rb,l,r,q,snr,sel,2026112600+i,weak,diag);case['estimator']=args.estimator
                if args.dmrs_residual:case['noise_obs']=None
                ret=run(dev,**case);row=compare(name,case,ret,threshold=8e-4 if weak else 2e-4)
                if args.receiver_check:
                    rec=receive(dev,ret['rx'],case['pilot'],l,q,case['noise_obs'],diag=diag,estimator=args.estimator)
                    for k in ('ls','est','cov','ri','w','gain','precision','E','sym','llr'):assert np.array_equal(rec[k],ret[k]),(name,'RX-only API',k)
                    row['receiver_only_api_exact']=True
                rows.append(row);geom=ret['geometry'];print(name,'PASS',row['raw_bit_errors'],row['channel_nmse'],{k:round(v['normalized_max'],8) for k,v in row['errors'].items()},row['cycles'],flush=True)
        assert rows and (args.case is None or len(rows)==len(args.case))
    maps=Path('/proc/self/maps').read_text();assert 'libvortex' in maps and 'libcuda.so' not in maps and 'libcudart.so' not in maps
    header=SDK/'cuPHY/src/cuphy/channel_eq/channel_eq.cu';est=SDK/'cuPHY/src/cuphy/ch_est/ch_est.cu';coeff=SDK/'testVectors/cuPhyChEstCoeffs.h5';result=dict(driver=driver,geometry=geom,no_cuda=True,rows=rows,source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (header,est,coeff)},wall_seconds=time.monotonic()-start)
    suffix=('-'+args.profile if args.profile else '-quick' if args.quick else '-'+ '-'.join(args.case) if args.case else '')+('-mu' if args.multiuser else '')+('-wfreq' if args.estimator=='wfreq' else '')+('-residual' if args.dmrs_residual else '')
    path=ROOT/('mimo-'+driver+suffix+'.json');path.write_text(json.dumps(result,indent=2));print('MIMO_PASS',path,flush=True)

if __name__=='__main__':main()
