"""Aerial native Vortex TX/RX with a time-domain OFDM bridge (no USRP)."""
import json,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from backend import ROOT,Device,ofdm_tx,ofdm_rx
from test_fft import cp_lengths,err
import notebook_backend as nb

def main():
    start=time.monotonic(); n=4096; cp=cp_lengths(n); assert nb.RB==273 and nb.F==3276 and nb.MCS==2
    cfg=SimpleNamespace(rnti=1234,data_scid=0,dmrs_scrm_id=41,scid=0)
    p=np.fromfile(nb.ASSETS/'reference-payload.bin',np.uint8)
    r=nb.Radio()
    try: grid=r.tx(0,cfg,p); txcycles=r.tx_cycles
    finally: r.close()
    assert grid.shape==(3276,14,1)
    taps=[[(0,.82+.13j),(3,.03-.015j)],[(0,.7-.23j),(5,.018+.025j)]]
    k=np.arange(nb.F)-nb.F//2
    rxs=[]; rx_cycles=[]; channel_errors=[]
    with Device() as d:
        wave,ofdm_tx_cycles=ofdm_tx(d,grid[:,:,0].T,n,cp)
        for ti in taps:
            y=np.zeros_like(wave)
            for delay,gain in ti:
                if delay: y[delay:]+=np.complex64(gain)*wave[:-delay]
                else: y+=np.complex64(gain)*wave
            recv,cy=ofdm_rx(d,y,n,nb.F,cp); rx_cycles.append(cy)
            h=sum(gain*np.exp(-2j*np.pi*k*delay/n) for delay,gain in ti)
            channel_errors.append(err(recv,grid[:,:,0].T.astype(np.complex128)*h)); rxs.append(recv.T)
    iq=np.stack(rxs,axis=2); r=nb.Radio()
    try:
        # The existing notebook recorder is enabled by a numeric SNR marker;
        # this deterministic test has no AWGN and does not report that marker.
        r.snr=100.; r.tx_cycles=txcycles
        for mode in ('Fused','Separable'):
            crc,payload=r.rx(0,cfg,cfg.dmrs_scrm_id,iq,mode)
            assert crc[0]==0 and np.array_equal(payload[0],p),(mode,int(crc[0]),np.count_nonzero(payload[0]!=p))
        rows=[{k:v for k,v in row.items() if k!='snr_db'} for row in r.records]
    finally: r.close()
    maps=Path('/proc/self/maps').read_text(); assert 'libvortex' in maps and 'libcuda.so' not in maps and 'libcudart.so' not in maps
    result=dict(profile=nb.PROFILE,n_fft=n,cp=cp,samples=len(wave),channel='deterministic two-tap per antenna, no noise, CP longer than channel delay',
                antenna_taps=[[[delay,gain.real,gain.imag] for delay,gain in ti] for ti in taps],
                payload_bytes=len(p),ofdm_tx_cycles=ofdm_tx_cycles,ofdm_rx_cycles=rx_cycles,tx_cycles=txcycles,
                channel_frequency_errors=channel_errors,receivers=rows,payload_errors=0,crc_errors=0,no_cuda=True,
                wall_seconds=time.monotonic()-start)
    path=ROOT/'aerial-ofdm-link-simx.json'; path.write_text(json.dumps(result,indent=2)); print('AERIAL_TIME_DOMAIN_LINK_PASS',path,json.dumps(result,default=str),flush=True)

if __name__=='__main__': main()
