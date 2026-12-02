"""Host NumPy implementation of the fixed-profile pyAerial PdschTx/PuschRx call boundary.

Only the supported configuration is accepted. No CuPy or CUDA Runtime import.
Change the import to this module; it is not a replacement for all of pyAerial.
"""
import ctypes as C
import os
from pathlib import Path
import numpy as np

_ROOT=Path(os.environ.get('CUPHY_VORTEX_BUILD_DIR',str(Path.home() / 'vortex-cuphy-api-20261125')))
_FRONT=Path(os.environ.get('CUPHY_VORTEX_FILTER_DIR',str(Path.home() / 'vortex-aerial-frontend-20261125')))
_lib=C.CDLL(str(_ROOT/'libcuphy_vortex.so'))
_lib.cuphyGetErrorName.argtypes=[C.c_int];_lib.cuphyGetErrorName.restype=C.c_char_p

class _Slot(C.Structure):
    _fields_=[(x,C.c_uint32) for x in ('slot','start_sym','mask','dmrs_id','scid','rnti','data_id','max_iter')]+[('beta_qam',C.c_float),('beta_dmrs',C.c_float)]

_P=C.c_void_p
for name,types in {
    'cuphyVortexPyCreatePdsch':[C.POINTER(_P),C.c_uint16],
    'cuphyVortexPyRunPdsch':[_P,C.POINTER(_Slot),_P,_P,C.POINTER(C.c_uint64)],
    'cuphyVortexPyCreatePusch':[C.POINTER(_P),C.c_uint16,_P,_P,_P],
    'cuphyVortexPyRunPusch':[_P,C.POINTER(_Slot),_P,_P,_P,_P,C.POINTER(C.c_uint64)],
    'cuphyDestroyPdschTx':[_P],'cuphyDestroyPuschRx':[_P],
}.items():
    f=getattr(_lib,name);f.argtypes=types;f.restype=C.c_int

def _check(s):
    if s:raise RuntimeError(_lib.cuphyGetErrorName(s).decode())
def _require(v,msg):
    if not v:raise NotImplementedError(msg)
def _one(x,default):
    if x is None:return default
    _require(len(x)==1,'only one UE');return x[0]
def _mask(x):
    _require(x is not None and len(x)==14 and all(v in (0,1) for v in x) and sum(x)==3,'three binary DMRS positions required')
    return sum(int(v)<<i for i,v in enumerate(x))
def _host(x):
    _require(not hasattr(x,'__cuda_array_interface__'),'Vortex Python adapter takes host NumPy arrays, not CUDA arrays')
    return np.asarray(x)
def _ptr(a):return C.c_void_p(a.ctypes.data)
def _config(slot,start,mask,dmrs_id,scid,rnti,data_id,iterations=12,beta_qam=1.,beta_dmrs=1.):
    _require(0<=slot<=319 and 0<=start<=1 and 0<=dmrs_id<=65535 and scid in (0,1) and 1<=rnti<=65535 and 0<=data_id<=1023 and 1<=iterations<=12,'unsupported slot or UE configuration')
    return _Slot(slot,start,mask,dmrs_id,scid,rnti,data_id,iterations,beta_qam,beta_dmrs)
def _static(num_rx_ant,num_tx_ant,num_ul_bwp,num_dl_bwp,mu,cuda_stream):
    _require((num_rx_ant,num_tx_ant,num_ul_bwp,num_dl_bwp,mu)==(1,1,106,106,1) and cuda_stream is None,'requires 1Rx/1Tx, 106RB, 30kHz and host-only synchronous stream')
def _fixed(n,cdm,rb,start_prb,ns,layers,ports,mcs,table,rate,qm,rv):
    _require((n,cdm,rb,start_prb,ns,layers,ports,mcs,table,rate,qm,rv)==(1,1,50,0,13,1,1,14,0,5530,4,0),'only 50RB MCS14 single-layer RV0 profile is supported')

class _Pipeline:
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def close(self):
        if getattr(self,'_h',None) and self._h.value:_check(self._destroy(self._h));self._h=_P()
    def __del__(self):
        try:self.close()
        except Exception:pass

class PdschTx(_Pipeline):
    """Original-style PdschTx.run keyword API; host output complex64 [freq,time,port]."""
    def __init__(self,*,cell_id=0,num_rx_ant=1,num_tx_ant=1,num_ul_bwp=106,num_dl_bwp=106,mu=1,cuda_stream=None):
        _static(num_rx_ant,num_tx_ant,num_ul_bwp,num_dl_bwp,mu,cuda_stream);self._h=_P();self._destroy=_lib.cuphyDestroyPdschTx;self.last_cycles=0
        _check(_lib.cuphyVortexPyCreatePdsch(C.byref(self._h),cell_id))
    def __call__(self,slot,tb_inputs,config,csi_rs_config=None,**kwargs):return self.run(tb_inputs=tb_inputs,slot=slot,pdsch_configs=config,csi_rs_configs=csi_rs_config,**kwargs)
    def run(self,*,tb_inputs,slot=0,pdsch_configs=None,num_ues=1,num_dmrs_cdm_grps_no_data=1,resource_alloc=1,prb_bitmap=None,start_prb=0,num_prbs=50,dmrs_syms=None,start_sym=0,num_symbols=13,
            scids=None,dmrs_scrm_ids=None,layers=None,dmrs_ports=None,bwp_starts=None,ref_points=None,rntis=None,data_scids=None,precoding_matrices=None,
            mcs_tables=None,mcs_indices=None,code_rates=None,mod_orders=None,rvs=None,num_prb_lbrms=None,max_layers=None,max_qms=None,csi_rs_configs=None,beta_qam=1.,beta_dmrs=1.):
        if pdsch_configs is not None:
            _require(len(pdsch_configs)==1 and len(pdsch_configs[0].ue_configs)==1,'one UE group required');g=pdsch_configs[0];u=g.ue_configs[0];_require(len(u.cw_configs)==1,'one codeword required');w=u.cw_configs[0]
            return self.run(tb_inputs=tb_inputs,slot=slot,num_dmrs_cdm_grps_no_data=g.num_dmrs_cdm_grps_no_data,resource_alloc=g.resource_alloc,prb_bitmap=g.prb_bitmap,start_prb=g.start_prb,num_prbs=g.num_prbs,dmrs_syms=g.dmrs_syms,start_sym=g.start_sym,num_symbols=g.num_symbols,
                scids=[u.scid],dmrs_scrm_ids=[u.dmrs_scrm_id],layers=[u.layers],dmrs_ports=[u.dmrs_ports],bwp_starts=[u.bwp_start],ref_points=[u.ref_point],rntis=[u.rnti],data_scids=[u.data_scid],precoding_matrices=None if u.precoding_matrix is None else [u.precoding_matrix],
                mcs_tables=[w.mcs_table],mcs_indices=[w.mcs_index],code_rates=[w.code_rate],mod_orders=[w.mod_order],rvs=[w.rv],num_prb_lbrms=[w.num_prb_lbrm],max_layers=[w.max_layers],max_qms=[w.max_qm],csi_rs_configs=csi_rs_configs,beta_qam=u.beta_qam,beta_dmrs=u.beta_dmrs)
        _fixed(num_ues,num_dmrs_cdm_grps_no_data,num_prbs,start_prb,num_symbols,_one(layers,1),_one(dmrs_ports,1),_one(mcs_indices,14),_one(mcs_tables,0),_one(code_rates,5530),_one(mod_orders,4),_one(rvs,0))
        _require(resource_alloc==1 and _one(bwp_starts,0)==0 and _one(ref_points,0)==0 and (precoding_matrices is None or all(m is None for m in precoding_matrices)) and not csi_rs_configs and _one(num_prb_lbrms,0)==0,'unsupported precoding, CSI-RS, LBRM or allocation')
        _require(len(tb_inputs)==1,'one TB required');p=_host(tb_inputs[0]);_require(p.dtype==np.uint8 and p.size==1857,'TB must contain 1857 uint8 bytes');p=np.ascontiguousarray(p.reshape(-1))
        a=_config(slot,start_sym,_mask(dmrs_syms),_one(dmrs_scrm_ids,41),_one(scids,0),_one(rntis,1234),_one(data_scids,41),beta_qam=beta_qam,beta_dmrs=beta_dmrs)
        raw=np.zeros((14,1272,2),dtype=np.float16);cyc=C.c_uint64()
        _check(_lib.cuphyVortexPyRunPdsch(self._h,C.byref(a),_ptr(p),_ptr(raw),C.byref(cyc)));self.last_cycles=cyc.value
        return np.asfortranarray((raw[...,0].astype(np.float32)+1j*raw[...,1].astype(np.float32)).T[...,None])

class PuschRx(_Pipeline):
    """Original-style PuschRx.run returning (TB CRC array, list of TB byte arrays)."""
    def __init__(self,*,cell_id=0,num_rx_ant=1,num_tx_ant=1,num_ul_bwp=106,num_dl_bwp=106,mu=1,cuda_stream=None,enable_cfo_correction=0,enable_weighted_ave_cfo_est=0,enable_to_estimation=0,enable_pusch_tdi=0,eq_coeff_algo=0,enable_per_prg_chest=0,enable_ul_rx_bf=0,ldpc_kernel_launch=None,chest_factory_settings_filename=None):
        _static(num_rx_ant,num_tx_ant,num_ul_bwp,num_dl_bwp,mu,cuda_stream)
        _require(not any([enable_cfo_correction,enable_weighted_ave_cfo_est,enable_to_estimation,enable_pusch_tdi,eq_coeff_algo,enable_per_prg_chest,enable_ul_rx_bf]) and ldpc_kernel_launch is None and chest_factory_settings_filename is None,'only legacy static estimator and RZF supported')
        w=np.fromfile(_FRONT/'wfreq.bin',dtype='<f4');sh=np.fromfile(_FRONT/'shift.bin',dtype='<f4');us=np.fromfile(_FRONT/'unshift.bin',dtype='<f4');_require((w.size,sh.size,us.size)==(1800,48,98),'invalid coefficient files')
        self._h=_P();self._destroy=_lib.cuphyDestroyPuschRx;self.last_cycles=0;self.last_cb_crc=None
        _check(_lib.cuphyVortexPyCreatePusch(C.byref(self._h),cell_id,_ptr(w),_ptr(sh),_ptr(us)))
    def __call__(self,slot,rx_slot,config,**kwargs):return self.run(rx_slot=rx_slot,slot=slot,pusch_configs=config,**kwargs)
    def run(self,*,rx_slot,slot=0,pusch_configs=None,num_ues=1,num_dmrs_cdm_grps_no_data=1,dmrs_scrm_id=41,start_prb=0,num_prbs=50,prg_size=1,num_ul_streams=1,dmrs_syms=None,dmrs_max_len=1,dmrs_add_ln_pos=2,start_sym=0,num_symbols=13,
            scids=None,layers=None,dmrs_ports=None,rntis=None,data_scids=None,mcs_tables=None,mcs_indices=None,code_rates=None,mod_orders=None,tb_sizes=None,rvs=None,ndis=None,max_iter=12):
        if pusch_configs is not None:
            _require(len(pusch_configs)==1 and len(pusch_configs[0].ue_configs)==1,'one UE group required');g=pusch_configs[0];u=g.ue_configs[0]
            return self.run(rx_slot=rx_slot,slot=slot,num_dmrs_cdm_grps_no_data=g.num_dmrs_cdm_grps_no_data,dmrs_scrm_id=g.dmrs_scrm_id,start_prb=g.start_prb,num_prbs=g.num_prbs,prg_size=g.prg_size,num_ul_streams=g.num_ul_streams,dmrs_syms=g.dmrs_syms,dmrs_max_len=g.dmrs_max_len,dmrs_add_ln_pos=g.dmrs_add_ln_pos,start_sym=g.start_sym,num_symbols=g.num_symbols,
                scids=[u.scid],layers=[u.layers],dmrs_ports=[u.dmrs_ports],rntis=[u.rnti],data_scids=[u.data_scid],mcs_tables=[u.mcs_table],mcs_indices=[u.mcs_index],code_rates=[u.code_rate],mod_orders=[u.mod_order],tb_sizes=[u.tb_size],rvs=[u.rv],ndis=[u.ndi],max_iter=max_iter)
        _fixed(num_ues,num_dmrs_cdm_grps_no_data,num_prbs,start_prb,num_symbols,_one(layers,1),_one(dmrs_ports,1),_one(mcs_indices,14),_one(mcs_tables,0),_one(code_rates,5530),_one(mod_orders,4),_one(rvs,0))
        _require((prg_size,num_ul_streams,dmrs_max_len,dmrs_add_ln_pos,start_sym,_one(tb_sizes,1857),_one(ndis,1))==(1,1,1,2,0,1857,1),'unsupported DMRS, HARQ or UE config')
        a=_config(slot,start_sym,_mask(dmrs_syms),dmrs_scrm_id,_one(scids,0),_one(rntis,1234),_one(data_scids,41),max_iter)
        x=_host(rx_slot);_require(x.shape==(1272,14,1) and np.iscomplexobj(x),'rx_slot must be complex host (1272,14,1)')
        raw=np.empty((14,1272,2),np.float16);raw[...,0]=x[:,:,0].T.real;raw[...,1]=x[:,:,0].T.imag
        tb=np.empty(1857,np.uint8);crc=np.empty(1,np.uint32);cbcrc=np.empty(2,np.uint32);cyc=C.c_uint64()
        _check(_lib.cuphyVortexPyRunPusch(self._h,C.byref(a),_ptr(raw),_ptr(tb),_ptr(crc),_ptr(cbcrc),C.byref(cyc)));self.last_cycles=cyc.value;self.last_cb_crc=cbcrc
        return crc,[tb]
