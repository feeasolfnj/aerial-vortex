import argparse,json,os,time
from pathlib import Path
import numpy as np
from backend import ROOT,Device,q15,fft,ofdm_tx,ofdm_rx
import official_model as official

def report(msg): print(msg,flush=True)
def err(output,reference,tol=3e-6):
    d=np.abs(output.astype(np.complex128)-reference); maxref=max(float(np.max(np.abs(reference))),1e-12)
    per=float(np.max(np.max(d,axis=-1)/np.maximum(np.max(np.abs(reference),axis=-1),1e-12)))
    result={'max_abs':float(d.max()),'normalized_max':float(d.max()/maxref),'per_transform_normalized_max':per,'rms':float(np.sqrt(np.mean(d*d)))}
    assert per<tol, result
    return result

def cp_lengths(n):
    return [n*11//128]+[n*9//128]*13

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--quick',action='store_true'); ap.add_argument('--float-only',action='store_true'); ap.add_argument('--aerial-only',action='store_true'); args=ap.parse_args()
    args.float_only |= args.aerial_only
    driver=os.environ.get('VORTEX_DRIVER','simx'); start=time.monotonic()
    if not args.float_only:
        x=np.fromfile(ROOT/'assets/q15-input.bin',np.int16).reshape(-1,2048,2)
        ref=np.fromfile(ROOT/'assets/q15-reference.bin',np.int16).reshape(2,2,len(x),2048,2)
    rng=np.random.default_rng(20261126)
    results={'driver':driver,'q15_validation':[],'q15_benchmark':[],'float_validation':[],'ofdm_validation':[]}
    if args.aerial_only:
        results['aerial_reference']=official.provenance(['5GModel/nr_matlab/pxsch/detPusch.m','5GModel/nr_matlab/util/bluestein_fft.m','5GModel/nr_matlab/util/bluestein_ifft.m'])
        report(results['aerial_reference'])
    with Device() as dev:
        results['geometry']={'cores':dev.cores,'warps_per_core':dev.warps,'threads_per_warp':dev.threads,'block_threads':dev.nt}
        for inv in ([] if args.float_only else [0,1]):
            for scale in [0,1]:
                batch=x[:1] if args.quick else x
                out,cy=q15(dev,batch,inv,scale); expected=ref[inv,scale,:len(batch)]
                diff=np.argwhere(out!=expected)
                if len(diff):
                    i,j,k=diff[0]; raise AssertionError(f'Q15 inv={inv} scale={scale} {len(diff)} components different; first {i,j,k}: {out[i,j,k]} vs {expected[i,j,k]}')
                row=dict(inverse=inv,scale=scale,cases=len(batch),components=int(out.size),stage_cycles=cy[0],exact=True)
                results['q15_validation'].append(row); report(row)
            for seedidx in ([0] if args.quick else [0,1,2]):
                out,cy=q15(dev,x[seedidx:seedidx+1],inv,True,repeat=1 if args.quick else 3)
                assert np.array_equal(out,ref[inv,1,seedidx:seedidx+1]); row=dict(inverse=inv,input_index=seedidx,stage_cycles=cy,total_cycles=[sum(t) for t in cy]); results['q15_benchmark'].append(row); report(row)
        sizes=[128,2048,4096] if args.quick else [128,256,512,1024,2048,4096,8192]
        for n in sizes:
            z=(rng.standard_normal((1 if args.quick else 3,n))+1j*rng.standard_normal((1 if args.quick else 3,n))).astype(np.complex64)
            if len(z)>1: z[1]=0;z[1,3]=1;z[2]=1+1j
            norms=['backward'] if args.quick else ['none','backward','unitary']
            for norm in norms:
                for inv in [0,1]:
                    output,cy=fft(dev,z,inv,norm)
                    expected=(np.fft.ifft(z,axis=-1)*n if inv else np.fft.fft(z,axis=-1))
                    if norm=='backward' and inv: expected/=n
                    if norm=='unitary': expected/=np.sqrt(n)
                    if args.aerial_only: expected=official.transform(z,inv,norm)
                    row=dict(n=n,inverse=inv,normalization=norm,transforms=len(z),cycles=cy,**err(output,expected)); results['float_validation'].append(row); report(row)
        for n,active in ([(4096,3276)] if args.quick else [(2048,1272),(4096,3276)]):
            cp=cp_lengths(n); symbols=len(cp)
            grid=(rng.choice([-3,-1,1,3],size=(symbols,active))+1j*rng.choice([-3,-1,1,3],size=(symbols,active))).astype(np.complex64)/np.float32(np.sqrt(10))
            wave,txcy=ofdm_tx(dev,grid,n,cp)
            full=np.zeros((symbols,n),np.complex64); lo=(n-active)//2; full[:,lo:lo+active]=grid
            tr=np.fft.ifft(np.fft.ifftshift(full,axes=-1),axis=-1,norm='ortho')
            wave_ref=np.concatenate([np.concatenate([sym[-c:],sym]) if c else sym for sym,c in zip(tr,cp)])
            recovered,rxcy=ofdm_rx(dev,wave,n,active,cp)
            row=dict(n=n,active=active,symbols=symbols,cp=cp,samples=len(wave),tx_cycles=txcy,rx_cycles=rxcy,wave_error=err(wave,wave_ref),roundtrip_error=err(recovered,grid)); results['ofdm_validation'].append(row); report(row)
        maps=Path('/proc/self/maps').read_text(); assert 'libvortex' in maps; assert 'libcuda.so' not in maps and 'libcudart.so' not in maps
        results['no_cuda_library']=True
    results['wall_seconds']=time.monotonic()-start
    suffix=('-quick' if args.quick else '')+('-float-only' if args.float_only else '')
    filename=ROOT/f'fft-{driver}{suffix}.json'; filename.write_text(json.dumps(results,indent=2)); report(f'PASS: {filename}')

if __name__=='__main__': main()
