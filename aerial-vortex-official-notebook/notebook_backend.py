"""CPU+Vortex backend used by the ORIGINAL notebook's configuration and loop.

The run boundary mirrors the pyAerial factories. The CPU TDL-A adaptation uses
the original 23 tap profile and AWGN equation, but is not bit-identical to the
original gpu3gppchan CUDA fading/RNG implementation.
"""
import ctypes as C
import json
import os
from pathlib import Path
from dataclasses import dataclass
import numpy as np

ROOT=Path(os.environ.get('VORTEX_OFFICIAL_ROOT',str(Path.home() / 'vortex-official-notebook-20261125')))
ASSETS=ROOT/'assets'
PROFILE=json.loads((ASSETS/'manifest.json').read_text())['profile']
RB,MCS,F,A,CB,N,W,QM,RATE10=[PROFILE[x] for x in ('RB','MCS','F','A','CB','N','W','QM','RATE10')]
_lib=C.CDLL(str(ROOT/'libofficial_vortex.so'))
P=C.c_void_p
class Cfg(C.Structure):_fields_=[(x,C.c_uint32) for x in ('slot','rnti','data_id','dmrs_id','scid','max_iter','rv','ndi','bank')]
class Stats(C.Structure):_fields_=[('cycles',C.c_uint64),('groups',C.c_uint64*6),('iterations',C.c_uint32),('syndrome',C.c_uint32),('noise',C.c_float*2)]
for n,args in {'vf_create':[C.c_char_p,C.POINTER(P)],'vf_destroy':[P],'vf_tx':[P,C.POINTER(Cfg),P,P,C.POINTER(C.c_uint64)],'vf_tx_code':[P,P],'vf_rx_soft':[P,C.c_uint,P],'vf_rx_llr':[P,P],
               'vf_rx_run':[P,C.POINTER(Cfg),P,P,P,C.POINTER(Stats)],'vf_rx_begin':[P,C.POINTER(Cfg),P],'vf_rx_step':[P,C.c_uint],
               'vf_rx_finish':[P,P,P,C.POINTER(Stats)],'vf_rx_measurements':[P,P,C.POINTER(C.c_uint64)],'vf_rx_measurement_inputs':[P,P,P]}.items():f=getattr(_lib,n);f.argtypes=args;f.restype=C.c_int
def check(r):
    if r:raise RuntimeError('native Vortex call failed; see diagnostic')
def ptr(a):return P(a.ctypes.data)
def require(x,msg):
    if not x:raise ValueError(msg)
def complex_grid(raw):return np.asfortranarray((raw[...,0]+1j*raw[...,1]).T[...,None].astype(np.complex64))
MEAS_ENABLED='VORTEX_ENABLE_MEASUREMENT' in os.environ
MEAS_FIELDS=('rssi_db','rssi_early_db','rsrp_db','rsrp_early_db','noise_pre_db','noise_post_db','sinr_pre_db','sinr_post_db','noise_early_db','sinr_early_db')

class Radio:
    def __init__(self):self.h=P();check(_lib.vf_create(os.fsencode(ASSETS),C.byref(self.h)));self.last_fused=None;self.last_measure=None;self.records=[];self.snr=None
    def close(self):
        if self.h:check(_lib.vf_destroy(self.h));self.h=P()
    def tx(self,slot,config,payload,rv=None):
        if rv is None:rv=config.cw_configs[0].rv if hasattr(config,'cw_configs') else 0
        c=Cfg(slot,config.rnti,config.data_scid,config.dmrs_scrm_id,config.scid,12,rv,1,0);p=np.ascontiguousarray(payload,dtype=np.uint8)
        require(p.shape==(A//8,),'profile TB size mismatch');g=np.empty((14,3276,2),np.float32);cy=C.c_uint64()
        check(_lib.vf_tx(self.h,C.byref(c),ptr(p),ptr(g),C.byref(cy)));self.tx_cycles=cy.value;return complex_grid(g)
    def rx(self,slot,config,dmrs_id,iq,mode='Fused',rv=None,ndi=None):
        x=np.asarray(iq);require(x.shape==(3276,14,2) and np.iscomplexobj(x),'dual-Rx grid shape mismatch');x=x[:F].transpose(2,1,0)
        raw=np.empty((2,14,F,2),np.float16);raw[...,0]=x.real;raw[...,1]=x.imag
        if rv is None:rv=getattr(config,'rv',0)
        if ndi is None:ndi=getattr(config,'ndi',1)
        c=Cfg(slot,config.rnti,config.data_scid,dmrs_id,config.scid,12,rv,ndi,int(mode!='Fused'));p=np.empty(A//8,np.uint8);crc=np.empty(1,np.uint32);st=Stats()
        if mode=='Fused':check(_lib.vf_rx_run(self.h,C.byref(c),ptr(raw),ptr(p),ptr(crc),C.byref(st)))
        else:
            check(_lib.vf_rx_begin(self.h,C.byref(c),ptr(raw)))
            for j in range(6):check(_lib.vf_rx_step(self.h,j))
            check(_lib.vf_rx_finish(self.h,ptr(p),ptr(crc),C.byref(st)))
        if mode=='Fused':self.last_fused=(p.copy(),crc.copy())
        elif self.last_fused is not None:
            require(np.array_equal(p,self.last_fused[0]) and np.array_equal(crc,self.last_fused[1]),'Fused/Separable data disagreement')
        measure=None
        if MEAS_ENABLED:
            # Read actual resident measurement output for independent diagnosis;
            # the device does all measurement calculation before these reads.
            v=np.empty(12,np.float32);cy=C.c_uint64();check(_lib.vf_rx_measurements(self.h,ptr(v),C.byref(cy)))
            h=np.empty((2,F,2),np.float32);n=np.empty(4,np.float32);check(_lib.vf_rx_measurement_inputs(self.h,ptr(h),ptr(n)))
            hp=np.sum(h.astype(np.float64)**2,axis=2);rsi=np.sum(raw[:,2].astype(np.float64)**2,axis=(1,2));gain=np.sum(hp*n[2:,None],axis=0)
            with np.errstate(divide='ignore',invalid='ignore'):
                db=lambda x:10*np.log10(x);ree=1/(1+gain);lam=np.minimum(10,1/(1-ree));precision=np.minimum(10000,1/(lam*ree));rssi=db(np.sum(rsi));rsrp=db(hp.mean());pre=db(np.mean(n[:2],dtype=np.float64))+.5;post=-db(np.mean(precision));expected=np.r_[db(rsi),[rssi,rssi,rsrp,rsrp,pre,post,rsrp-pre,-post,pre,rsrp-pre]]
            np.testing.assert_allclose(v,expected,atol=5e-4,rtol=5e-6,err_msg='resident Aerial measurement reference mismatch')
            finite=np.isfinite(expected);err=float(np.max(np.abs(v[finite]-expected[finite]))) if finite.any() else 0.
            if mode=='Fused':self.last_measure=v.copy()
            elif self.last_measure is not None:np.testing.assert_allclose(v,self.last_measure,atol=5e-4,rtol=5e-6)
            measure=dict(per_rx_rssi_db=list(map(float,v[:2])),**dict(zip(MEAS_FIELDS,map(float,v[2:]))),cycles=cy.value,max_abs_reference_error_db=err)
            print('RESIDENT_MEASUREMENT '+json.dumps(measure),flush=True)
        if self.snr is not None:
            row=dict(snr_db=float(self.snr),slot=slot,receiver=mode,cycles=st.cycles,stage_cycles=list(st.groups),iterations=st.iterations,syndrome=st.syndrome,crc=int(crc[0]),noise=list(st.noise),tx_cycles=self.tx_cycles)
            if measure is not None:row.update(measurement=measure,full_rx_cycles=st.cycles+measure['cycles'])
            self.records.append(row);print('VORTEX_SLOT '+json.dumps(row),flush=True)
        return crc,[p]
    def preflight(self):
        from types import SimpleNamespace
        u=SimpleNamespace(rnti=1234,data_scid=0,dmrs_scrm_id=41,scid=0);p=np.fromfile(ASSETS/'reference-payload.bin',np.uint8)
        g=self.tx(0,u,p);ref=complex_grid(np.fromfile(ASSETS/'reference-grid.bin',dtype='<f4').reshape(14,3276,2))
        code=np.empty(CB*N*W,np.uint32);check(_lib.vf_tx_code(self.h,ptr(code)));cref=np.fromfile(ASSETS/'reference-code.bin',dtype='<u4')
        ge=int(np.count_nonzero(g!=ref));ce=int(np.count_nonzero(code!=cref));
        if ge or ce:
            if ce:
                wh=np.flatnonzero(code!=cref);print('CODE_DIFF',[(int(j),hex(int(code[j])),hex(int(cref[j]))) for j in wh[:8]],flush=True)
            if ge:
                wh=np.argwhere(g!=ref);print('GRID_DIFF',[(x.tolist(),str(g[tuple(x)]),str(ref[tuple(x)])) for x in wh[:8]],flush=True)
        require(ge==0 and ce==0,f'independent code/grid mismatch: packed words={ce}, RE={ge}')
        print(f'PREFLIGHT_TX full code and grid match (BG{PROFILE["BG"]}, {CB} CB)',flush=True)
        iq=np.concatenate((g*np.complex64(.82+.13j),g*np.complex64(.7-.23j)),axis=2)
        for mode in ('Fused','Separable'):
            cr,ps=self.rx(0,u,41,iq,mode);require(cr[0]==0 and np.array_equal(ps[0],p),'noiseless reference TB failed')
            ref_rm=ASSETS/'reference-rm.bin'
            if ref_rm.exists():
                llr=np.empty(PROFILE['G'],np.float32);check(_lib.vf_rx_llr(self.h,ptr(llr)))
                bad=int(np.count_nonzero((llr<0)!=np.fromfile(ref_rm,np.uint8)));require(bad==0,f'noiseless LLR sign errors before LDPC: {bad}')
            print(f'PREFLIGHT_RX {mode} payload and CRC match',flush=True)
        print(f'PREFLIGHT BG{PROFILE["BG"]}/Z{PROFILE["Z"]} blocks={CB} full bits={CB*N*PROFILE["Z"]} code_errors={ce} grid_errors={ge} both_receivers=PASS',flush=True)

_radio=None
def install_radio(r):
    global _radio
    _radio=r
def fixed_group(g,tx=False):
    require(g.num_prbs==RB and g.start_prb==0 and g.start_sym==2 and g.num_symbols==12 and g.num_dmrs_cdm_grps_no_data==2 and list(g.dmrs_syms)==[0,0,1]+[0]*11 and len(g.ue_configs)==1,'profile RB/CDM2/12-symbol config required')
    u=g.ue_configs[0];require(u.layers==1 and u.dmrs_ports==1,'only one layer/port')
    w=u.cw_configs[0] if tx else u
    require((w.mcs_table,w.mcs_index,w.code_rate,w.mod_order)==(0,MCS,RATE10,QM) and 0<=w.rv<=3,'profile MCS, RV0..3 required')
    if tx:require(len(u.cw_configs)==1 and g.resource_alloc==1 and u.precoding_matrix is None and u.beta_qam==1 and u.beta_dmrs==1 and u.bwp_start==0 and u.ref_point==0,'unsupported TX parameters')
    else:require(u.tb_size==A//8 and u.ndi in (0,1) and g.dmrs_max_len==1 and g.dmrs_add_ln_pos==0 and g.num_ul_streams==1,'unsupported RX parameters')
    return u
class Tx:
    def __call__(self,*,slot,tb_inputs,config):require(len(tb_inputs)==len(config)==1,'one TB');return _radio.tx(slot,fixed_group(config[0],True),tb_inputs[0])
class Rx:
    def __init__(self,mode):self.mode=mode
    def __call__(self,*,slot,rx_slot,config):
        require(len(config)==1,'one UE group');return _radio.rx(slot,fixed_group(config[0]),config[0].dmrs_scrm_id,rx_slot,self.mode)
class PdschTxPipelineFactory:
    def create(self,config,cuda_stream):require(config.num_tx_ant==1 and config.num_dl_bwp==273 and config.mu==1,'TX static mismatch');return Tx()
class PuschRxPipelineFactory:
    def create(self,config,cuda_stream):require(config.num_rx_ant==2 and config.num_ul_bwp==273 and config.eq_coeff_algo==1 and config.enable_pusch_tdi==1,'RX static mismatch');return Rx('Fused')
class SeparablePuschRxPipelineFactory:
    def create(self,config,cuda_stream):require(config.num_rx_ant==2 and config.eq_coeff_algo==1,'RX static mismatch');return Rx('Separable')
class CudaStream:
    # Host synchronous compatibility for notebook factory signature; NOT CUDA.
    def synchronize(self):pass
class PuschLdpcKernelLaunch:
    PUSCH_RX_ENABLE_DRIVER_LDPC_LAUNCH=0
    PUSCH_RX_LDPC_STREAM_SEQUENTIAL=1

@dataclass
class TdlChannelConfig:
    delay_profile:str;delay_spread:float;max_doppler_shift:float;n_bs_ant:int;n_ue_ant:int
class CdlChannelConfig:
    def __init__(self,**kw):raise NotImplementedError('CPU CDL path not ported')
class FadingChannel:
    def __init__(self,channel_config,n_sc,numerology,n_fft,n_symbol_slot,cuda_stream):
        c=channel_config;require(c.delay_profile=='A' and c.n_bs_ant==2 and c.n_ue_ant==1 and numerology==1 and n_fft==4096 and n_sc==3276 and n_symbol_slot==14,'TDL-A fixed configuration')
        tab=json.loads((ASSETS/'tdl-a.json').read_text());self.p=10**(np.array(tab['powers_db'])/10);self.p/=self.p.sum();delay=np.array(tab['delays'])*c.delay_spread*1e-9
        f=(np.arange(n_sc)-n_sc//2)*30e3;self.phase=np.exp(-2j*np.pi*delay[:,None]*f[None,:]);self.fd=c.max_doppler_shift;self.ns=n_symbol_slot;self.rng=np.random.default_rng(int(os.environ.get('VORTEX_NOTEBOOK_SEED','20261124'))+77);self.ntaps=len(delay);self.sos=32
    def reset(self):self.phi=self.rng.uniform(0,2*np.pi,(2,self.ntaps,self.sos));self.angles=self.rng.uniform(0,2*np.pi,(2,self.ntaps,self.sos))
    def __call__(self,*,freq_in,tti_idx,snr_db,enable_swap_tx_rx):
        require(enable_swap_tx_rx and freq_in.shape==(1,1,1,14,3276),'channel input layout mismatch')
        # Jakes-like independent 32-tone Rayleigh process per antenna/tap;
        # same Aerial 23-tap normalized PDP and AWGN variance (not its CUDA RNG).
        time=(tti_idx+np.arange(self.ns)/self.ns)*.0005
        g=np.exp(1j*(self.phi[:,:,:,None]+2*np.pi*self.fd*np.cos(self.angles[:,:,:,None])*time))/np.sqrt(self.sos)
        taps=g.sum(axis=2)*np.sqrt(self.p)[None,:,None];h=np.einsum('rlt,lf->rtf',taps,self.phase,optimize=True)
        y=h*freq_in[0,0,0][None,:,:];sigma=np.sqrt(.5/10**(snr_db/10));noise=(self.rng.normal(0,sigma,y.shape)+1j*self.rng.normal(0,sigma,y.shape))
        return (y+noise).astype(np.complex64)[None,None,...]

class SimulationMonitor:
    def __init__(self,cases,snrs):self.rows=[];self.snr=None
    def step(self,snr):self.snr=float(snr);_radio.snr=self.snr;print(f'NOTEBOOK_SNR {self.snr}',flush=True)
    def update(self,**kw):pass
    def finish_step(self,num_tbs,num_tb_errors):
        for k,v in num_tb_errors.items():
            r=dict(snr_db=self.snr,receiver=k,trials=num_tbs,tb_errors=v,bler=v/num_tbs);self.rows.append(r);print('NOTEBOOK_BLER '+json.dumps(r),flush=True)
    def finish(self):_radio.snr=None
