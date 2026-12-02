"""Host-side pyAerial-style adapter. Physical-layer arithmetic uses Vortex."""
import ctypes as C
from dataclasses import dataclass
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from geometry import check, csi_plan, srs_sequence_cfg

ROOT=Path(os.environ.get('VORTEX_RS_ROOT',str(Path.home() / 'vortex-reference-signals-20261125')))
ASSETS=ROOT/'assets'
P=C.c_void_p
U=C.c_uint32

class Term(C.Structure):_fields_=[('sc',U),('sym',U),('m',U),('sign',C.c_int32)]
class Plan(C.Structure):_fields_=[('port',U),('out_rb',U),('count',U),('t',Term*8)]
class CsiMeta(C.Structure):_fields_=[(x,U) for x in ('n','nsc','ports','rows_out','slot','identity')]+[('beta',C.c_float)]
class SrsMeta(C.Structure):_fields_=[(x,U) for x in ('prime','root','symbol','comb_offset','nant')]
class Stats(C.Structure):_fields_=[('cycles',C.c_uint64*10),('cores',U),('warps',U),('threads',U)]

NAMES=('CSI Gold','CSI mapping','CSI correlation/CDM','SRS ZC','SRS mapping','SRS ZC removal','SRS wide filter','SRS delay','SRS narrow filter','SRS PRG/metrics')

def ptr(a):return P(a.ctypes.data)
def status(v):
    if v:raise RuntimeError('native reference-signal device call failed')
def csi_desc(c,bwp):
    plan=csi_plan(c,bwp);p=(Plan*len(plan.entries))()
    for i,e in enumerate(plan.entries):
        p[i].port=e.port;p[i].out_rb=e.out_rb;p[i].count=len(e.terms)
        for j,t in enumerate(e.terms):p[i].t[j]=Term(t.sc,t.sym,t.m,t.sign)
    return plan,CsiMeta(len(p),bwp*12,plan.ports,plan.rows_out,c.idx_slot_in_frame,c.scramb_id,c.beta),p
def arr(a,shape):
    a=np.asarray(a);check(a.shape==shape and np.iscomplexobj(a),'invalid frequency grid shape/type');return a
def cgrid(a):return np.ascontiguousarray(a.transpose(2,1,0),dtype=np.complex64)
def original_order(a):return np.asfortranarray(a.transpose(2,1,0))
def fp16_grid(a):return (a.real.astype(np.float16).astype(np.float32)+1j*a.imag.astype(np.float16).astype(np.float32)).astype(np.complex64)

class HostArray(np.ndarray):
    """Host array with explicit .get() used by the original CSI notebook."""
    def get(self):return np.array(self,copy=True)


class Native:
    def __init__(self):
        self.lib=C.CDLL(str(ROOT/'libreference_signals_vortex.so'));self.h=P();self.records=[]
        specs={'rs_create':[C.c_char_p,C.POINTER(P)],'rs_destroy':[P],
               'rs_csi_tx':[P,C.POINTER(CsiMeta),C.POINTER(Plan),P,C.POINTER(Stats)],
               'rs_csi_rx':[P,C.POINTER(CsiMeta),C.POINTER(Plan),U,P,P,C.POINTER(Stats)],
               'rs_srs_tx':[P,C.POINTER(SrsMeta),P,C.POINTER(Stats)],
               'rs_srs_rx':[P,C.POINTER(SrsMeta),P,P,P,P,C.POINTER(Stats)]}
        for name,a in specs.items():f=getattr(self.lib,name);f.argtypes=a;f.restype=C.c_int
        check(C.sizeof(Plan)==140,'host/device descriptor ABI');status(self.lib.rs_create(os.fsencode(ASSETS),C.byref(self.h)))
    def close(self):
        if self.h:status(self.lib.rs_destroy(self.h));self.h=P()
    def record(self,case,s):
        d={'case':case,'cores':s.cores,'warps':s.warps,'threads':s.threads,'cycle_total':sum(s.cycles),
           'cycle_stages':{n:int(v) for n,v in zip(NAMES,s.cycles) if v}}
        self.records.append(d);print('VORTEX_RS '+json.dumps(d),flush=True)
    def csi_tx(self,c,bwp,grid):
        plan,meta,desc=csi_desc(c,bwp);v=cgrid(arr(grid,(12*bwp,14,plan.ports))).copy();s=Stats()
        status(self.lib.rs_csi_tx(self.h,C.byref(meta),desc,ptr(v),C.byref(s)));self.record('CSI-RS TX',s);return original_order(v)
    def csi_rx(self,c,bwp,grid):
        plan,meta,desc=csi_desc(c,bwp);nr=grid.shape[2];v=cgrid(arr(grid,(12*bwp,14,nr)));o=np.empty((nr,plan.ports,plan.rows_out),np.complex64);s=Stats()
        status(self.lib.rs_csi_rx(self.h,C.byref(meta),desc,nr,ptr(v),ptr(o),C.byref(s)));self.record('CSI-RS RX',s);return original_order(o).view(HostArray)
    def srs_tx(self,c):
        _,prime,q=srs_sequence_cfg(c);m=SrsMeta(prime,q,c.start_sym,c.comb_offset,1);v=np.empty((1,14,3276),np.complex64);s=Stats()
        status(self.lib.rs_srs_tx(self.h,C.byref(m),ptr(v),C.byref(s)));self.record('SRS TX',s);return original_order(fp16_grid(v))
    def srs_rx(self,c,nr,grid):
        _,prime,q=srs_sequence_cfg(c);m=SrsMeta(prime,q,c.start_sym,c.comb_offset,nr);v=cgrid(fp16_grid(arr(grid,(3276,1,nr))));h=np.empty((nr,136),np.complex64);energy=np.empty_like(h);corr=np.empty(68,np.complex64);s=Stats()
        status(self.lib.rs_srs_rx(self.h,C.byref(m),ptr(v),ptr(h),ptr(energy),ptr(corr),C.byref(s)));self.record('SRS RX',s)
        # Only fields actually computed by the implementation. No fabricated
        # L2 normalization/TO units/noise debias/multiport metrics.
        return SimpleNamespace(ch_est=h.T[...,None].copy(order='F'),prg_signal_energy=energy.real.T.copy(),prg_residual_energy=energy.imag.T.copy(),adjacent_sc_correlation=corr)

_native=None
def install(n):
    global _native
    _native=n

class CudaStream:
    """Synchronous compatibility object; it is not a CUDA stream."""
    def synchronize(self):pass
    def __enter__(self):return self
    def __exit__(self,*_):pass

class CsiRsTx:
    def __init__(self,num_prb_dl_bwp,num_ant_dl=None,cuda_stream=None):check(len(num_prb_dl_bwp)==1,'single cell');self.bwp=num_prb_dl_bwp[0]
    def __call__(self,config,tx_buffers):
        check(len(config.csirs_configs)==len(tx_buffers)==1 and len(config.csirs_configs[0])==1 and not config.precoding_matrices,'one nonprecoded CSI resource')
        return [_native.csi_tx(config.csirs_configs[0][0],self.bwp,tx_buffers[0])]

class CsiRsRx:
    def __init__(self,num_prb_dl_bwp,cuda_stream=None):check(len(num_prb_dl_bwp)==1,'single cell');self.bwp=num_prb_dl_bwp[0]
    def __call__(self,rx_data,config):
        check(len(rx_data)==len(config.csirs_configs)==1 and len(config.csirs_configs[0])==1 and list(config.ue_cell_association)==[0],'one CSI resource and UE')
        return [[_native.csi_rx(config.csirs_configs[0][0],self.bwp,rx_data[0])]]

class SrsTx:
    def __init__(self,num_max_srs_ues,num_slot_per_frame,num_symb_per_slot,cuda_stream=None):
        check((num_max_srs_ues,num_slot_per_frame,num_symb_per_slot)==(1,20,14),'SRS setup')
    def __call__(self,config):check(len(config.srs_configs)==1,'one SRS resource');return [_native.srs_tx(config.srs_configs[0])]

class SrsRx:
    def __init__(self,num_rx_ant,chest_algo_idx,enable_delay_offset_correction,chest_params,num_max_srs_ues,cuda_stream=None):
        check(len(num_rx_ant)==1 and 1<=num_rx_ant[0]<=32 and chest_algo_idx==0 and enable_delay_offset_correction==1 and chest_params is None and num_max_srs_ues==1,'SRS MMSE setup')
        self.nr=num_rx_ant[0]
    def __call__(self,rx_data,config):
        check(len(rx_data)==len(config.srs_cell_configs)==len(config.srs_ue_configs)==1,'one SRS UE/cell')
        u=config.srs_ue_configs[0];c=u.srs_config;cell=config.srs_cell_configs[0]
        check((u.cell_idx,u.prg_size,u.start_prg,u.num_prgs,cell.srs_start_sym,cell.num_srs_sym)==(0,2,0,136,c.start_sym,1) and list(u.srs_ant_port_to_ue_ant_map)==[0],'SRS PRG or port mapping')
        return [_native.srs_rx(c,self.nr,rx_data[0])]

@dataclass
class TdlChannelConfig:
    delay_profile:str;delay_spread:float;max_doppler_shift:float;n_bs_ant:int;n_ue_ant:int

class CdlChannelConfig:
    def __init__(self,**_):raise NotImplementedError('CDL spatial model is not ported yet; use explicit TDL choice')

class FadingChannel:
    """Host TDL frequency-domain adaptation, not original gpu3gppchan CUDA."""
    def __init__(self,channel_config,n_sc,numerology,n_fft,n_symbol_slot,cuda_stream=None):
        self.c=channel_config;self.nsc=n_sc;self.ns=n_symbol_slot
        check(numerology==1 and n_fft==4096 and 1<=n_sc<=3276 and 1<=self.ns<=14,'channel OFDM config')
        p=json.loads((ASSETS/'tdl_profiles.json').read_text())[self.c.delay_profile];self.p=10**(np.array(p['powers_db'])/10);self.p/=self.p.sum()
        delay=np.array(p['delays'])*self.c.delay_spread*1e-9;f=(np.arange(n_sc)-n_sc//2)*30e3;self.phase=np.exp(-2j*np.pi*delay[:,None]*f[None,:])
        self.rng=np.random.default_rng(int(os.environ.get('VORTEX_RS_SEED','20261125')));self.reset()
    def reset(self):
        n=(self.c.n_ue_ant,self.c.n_bs_ant,len(self.p),32);self.phi=self.rng.uniform(0,2*np.pi,n);self.angles=self.rng.uniform(0,2*np.pi,n)
    def __call__(self,*,freq_in,tti_idx,snr_db,enable_swap_tx_rx):
        c=self.c;nt=c.n_ue_ant if enable_swap_tx_rx else c.n_bs_ant
        check(freq_in.shape==(1,1,nt,self.ns,self.nsc),'TDL input layout')
        ts=(tti_idx+np.arange(self.ns)/14)*.0005
        g=np.exp(1j*(self.phi[...,None]+2*np.pi*c.max_doppler_shift*np.cos(self.angles[...,None])*ts))/np.sqrt(32.)
        taps=g.sum(axis=3)*np.sqrt(self.p)[None,None,:,None]
        # Original gpu3gppchan CFR format: cell, UE, symbol, UE-ant, BS-ant, SC.
        h=np.einsum('ubls,lf->subf',taps,self.phase,optimize=True).astype(np.complex64)
        self.cfr=h[None,None,...]
        y=np.einsum('subf,usf->bsf',h,freq_in[0,0]) if enable_swap_tx_rx else np.einsum('subf,bsf->usf',h,freq_in[0,0])
        sigma=np.sqrt(.5/10**(snr_db/10));noise=self.rng.normal(0,sigma,y.shape)+1j*self.rng.normal(0,sigma,y.shape)
        return (y+noise).astype(np.complex64)[None,None,...]
    def get_channel_frequency_response(self):return self.cfr
