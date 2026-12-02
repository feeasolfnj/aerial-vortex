#!/usr/bin/env python3
"""Exercise original-style Python upper-layer calls on host NumPy arrays."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as N
import numpy as np
from aerial_backend import PdschTx,PuschRx,BACKEND

def dmrs(pos):return [int(i in pos) for i in range(14)]
def complex_grid(raw):return np.asfortranarray((raw[...,0].astype(np.float32)+1j*raw[...,1].astype(np.float32)).T[...,None])
def main():
    assert BACKEND=='vortex'
    pdsch,front,dec=map(Path,sys.argv[1:4])
    static=dict(cell_id=0,num_rx_ant=1,num_tx_ant=1,num_ul_bwp=106,num_dl_bwp=106,mu=1)
    with PdschTx(**static) as tx:
        for name in ('pdsch32','pdsch16'):
            p=pdsch/name;c=json.loads((p/'fixture.json').read_text());tb=np.fromfile(p/'payload.bin',np.uint8)
            if name=='pdsch32':
                grid=tx.run(tb_inputs=[tb],slot=c['slot'],num_prbs=50,dmrs_syms=dmrs(c['dmrs']),start_sym=c['start'],num_symbols=13,
                    rntis=[c['rnti']],dmrs_scrm_ids=[c['id']],scids=[c['scid']],data_scids=[c['data_id']],mcs_indices=[14],code_rates=[5530],mod_orders=[4])
            else:
                cw=N(mcs_table=0,mcs_index=14,code_rate=5530,mod_order=4,rv=0,num_prb_lbrm=0,max_layers=1,max_qm=4)
                ue=N(cw_configs=[cw],scid=c['scid'],dmrs_scrm_id=c['id'],layers=1,dmrs_ports=1,bwp_start=0,ref_point=0,rnti=c['rnti'],data_scid=c['data_id'],precoding_matrix=None,beta_qam=c['beta_qam'],beta_dmrs=c['beta_dmrs'])
                conf=N(ue_configs=[ue],num_dmrs_cdm_grps_no_data=1,resource_alloc=1,prb_bitmap=None,start_prb=0,num_prbs=50,dmrs_syms=dmrs(c['dmrs']),start_sym=c['start'],num_symbols=13)
                grid=tx(c['slot'],[tb],[conf])
            ref=np.fromfile(p/'grid.bin',dtype='<f2' if c['half'] else '<f4').reshape(14,1272,2).astype(np.float16)
            valid=np.zeros((14,1272),bool);valid[c['start']:c['start']+13,:600]=True;ref[~valid]=0
            err=int(np.count_nonzero(grid!=complex_grid(ref)))
            assert grid.shape==(1272,14,1) and grid.dtype==np.complex64 and grid.flags.f_contiguous and err==0
            print('PY_PDSCH',name,'errors',err,'cycles',tx.last_cycles,flush=True)
        # Controlled compatibility loopback of the common single-layer data
        # primitives, not an actual gNB-DL-to-gNB-UL protocol assertion.
        loop_tb=np.fromfile(dec/'link50-front-flat'/'payload.bin',np.uint8)
        loop_grid=tx.run(tb_inputs=[loop_tb],slot=0,dmrs_syms=dmrs([0,5,10]),rntis=[1234],dmrs_scrm_ids=[41],data_scids=[41])
        loop_iq=np.asfortranarray(loop_grid*np.complex64(.88+.16j))
        loop_tx_cycles=tx.last_cycles
    with PuschRx(**static,eq_coeff_algo=0) as rx:
        for name in ('link50-front-flat','link50-front-awgn18'):
            raw=np.fromfile(front/name/'rx.bin',dtype='<f2').reshape(14,1272,2);iq=complex_grid(raw)
            u=N(scid=0,layers=1,dmrs_ports=1,rnti=1234,data_scid=41,mcs_table=0,mcs_index=14,code_rate=5530,mod_order=4,tb_size=1857,rv=0,ndi=1)
            cfg=N(ue_configs=[u],num_dmrs_cdm_grps_no_data=1,dmrs_scrm_id=41,start_prb=0,num_prbs=50,prg_size=1,num_ul_streams=1,dmrs_syms=dmrs([0,5,10]),dmrs_max_len=1,dmrs_add_ln_pos=2,start_sym=0,num_symbols=13)
            if name.endswith('flat'):crc,tbs=rx.run(rx_slot=iq,slot=0,dmrs_syms=dmrs([0,5,10]),num_prbs=50,mcs_indices=[14],code_rates=[5530],mod_orders=[4],tb_sizes=[1857])
            else:crc,tbs=rx(0,iq,[cfg])
            ref=np.fromfile(dec/name/'payload.bin',np.uint8);err=int(np.count_nonzero(tbs[0]!=ref))
            assert err==0 and crc[0]==0 and np.all(rx.last_cb_crc==0)
            print('PY_PUSCH',name,'payload_errors',err,'crc',crc.tolist(),'cycles',rx.last_cycles,flush=True)
        try:rx.run(rx_slot=iq,dmrs_syms=dmrs([0,5,10]),num_prbs=51)
        except NotImplementedError:print('PY_NEGATIVE unsupported_51rb rejected',flush=True)
        else:raise AssertionError('unsupported configuration accepted')
        crc,tbs=rx.run(rx_slot=loop_iq,slot=0,dmrs_syms=dmrs([0,5,10]),rntis=[1234],dmrs_scrm_id=41,data_scids=[41])
        e=int(np.count_nonzero(loop_tb!=tbs[0]));assert e==0 and crc[0]==0 and np.all(rx.last_cb_crc==0)
        print('PY_LOOPBACK actual_tx_grid=1 payload_errors',e,'tx_cycles',loop_tx_cycles,'rx_cycles',rx.last_cycles,flush=True)
    mods=[s for s in sys.modules if s.split('.')[0] in ('cupy','cuda','torch','tensorflow')];assert not mods,mods
    shared=[x for x in Path('/proc/self/maps').read_text().splitlines() if 'libvortex' in x or 'libcuda.so' in x or 'libcudart.so' in x]
    assert all('libcuda.so' not in s and 'libcudart.so' not in s for s in shared)
    print('PY_MODULES no_cuda_modules=1')
    print('PY_SHARED',sorted({s.split()[-1] for s in shared}))
    print('PY_API_PASSED!')
if __name__=='__main__':main()
