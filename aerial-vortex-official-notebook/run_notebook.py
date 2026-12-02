#!/usr/bin/env python3
"""Execute original Aerial notebook code cells with CPU+Vortex backend.

Only import cell and four bounded experiment parameters are replaced. Original
config/TDL call/BLER loop and timing cells are executed from the actual file.
"""
import argparse,ast,hashlib,json,os,re,time,math
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass,field
from typing import Any,Dict,List,Tuple,Optional
from types import SimpleNamespace
import numpy as np
import notebook_backend as b

def source_defs(path,names,ns,cls=False):
    tree=ast.parse(path.read_text());kind=ast.ClassDef if cls else ast.FunctionDef
    nodes=[x for x in tree.body if isinstance(x,kind) and x.name in names]
    assert {x.name for x in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)

def main():
    p=argparse.ArgumentParser();p.add_argument('--sdk',type=Path,required=True);p.add_argument('--snr',type=float,nargs='+',default=[-6,0,10,20]);p.add_argument('--slots',type=int,default=2);p.add_argument('--seed',type=int,default=20261124);p.add_argument('--preflight-only',action='store_true');a=p.parse_args();assert a.slots>0
    os.environ['VORTEX_NOTEBOOK_SEED']=str(a.seed);np.random.seed(a.seed)
    nb=a.sdk/'pyaerial/notebooks/example_pusch_simulation.ipynb';cells=[''.join(c['source']) for c in json.loads(nb.read_text())['cells'] if c['cell_type']=='code'];assert len(cells)==6
    r=b.Radio();b.install_radio(r)
    try:
        r.preflight()
        libs=Path('/proc/self/maps').read_text();assert 'libcuda.so' not in libs and 'libcudart.so' not in libs and 'libvortex' in libs
        if a.preflight_only:
            print('VORTEX_PROFILE_PREFLIGHT_PASSED!',flush=True);return
        # Preserve the official timing cells, but use a monotonic host clock:
        # WSL wall time can step during simulation.
        ns=dict(np=np,cp=np,defaultdict=defaultdict,os=os,time=SimpleNamespace(time=time.perf_counter),math=math,dataclass=dataclass,field=field,Any=Any,Dict=Dict,List=List,Tuple=Tuple,Optional=Optional,
                __name__='__main__')
        for name in ('PdschTxPipelineFactory','PuschRxPipelineFactory','SeparablePuschRxPipelineFactory','CudaStream','PuschLdpcKernelLaunch','FadingChannel','TdlChannelConfig','CdlChannelConfig','SimulationMonitor'):ns[name]=getattr(b,name)
        @dataclass
        class SlotConfig:pass
        @dataclass
        class PipelineConfig:pass
        ns.update(SlotConfig=SlotConfig,PipelineConfig=PipelineConfig)
        sdk=a.sdk/'pyaerial/src/aerial/phy5g'
        source_defs(sdk/'config.py',['PuschUeConfig','PuschConfig','AerialPuschRxConfig','AerialPdschTxConfig','PdschCwConfig','PdschUeConfig','PdschConfig'],ns,True)
        source_defs(sdk/'ldpc/util.py',['get_mcs','get_tb_size','random_tb'],ns)
        # Cell 0 imports CUDA. Its dependencies are explicitly injected above.
        # Cells 2..5 are executed exactly as stored in the source notebook.
        params=cells[1];replace={'esno_db_range':f'np.array({a.snr!r}, dtype=float)','num_slots':str(a.slots),'min_num_tb_errors':str(a.slots+1)}
        if b.RB!=273:replace['num_prbs']=str(b.RB)
        if b.MCS!=2:replace['mcs_index']=str(b.MCS)
        for k,v in replace.items():params,n=re.subn(rf'(?m)^{k}\s*=.*$',f'{k} = {v}',params);assert n==1
        exec(compile(params,str(nb)+':params','exec'),ns)
        assert (ns['tb_size'],ns['mod_order'],ns['code_rate'],ns['num_rx_ant'],ns['num_symbols'])==(b.A,b.QM,b.RATE10/10,2,12)
        print('OFFICIAL_NOTEBOOK '+json.dumps(dict(path=str(nb),sha256=hashlib.sha256(nb.read_bytes()).hexdigest(),changed_params=replace,original_cells=[2,3,4,5],rb=b.RB,mcs=b.MCS,tbs=b.A,rx=2,tx=1,channel='TDL-A CPU PDP+SoS',separable='same native kernels via stage-by-stage boundary')),flush=True)
        for i in range(2,6):exec(compile(cells[i],str(nb)+f':cell{i}','exec'),ns)
        rows=ns['monitor'].rows;records=r.records
        for row in rows:
            v=[x for x in records if x['receiver']==row['receiver'] and x['snr_db']==row['snr_db']];assert len(v)==row['trials'];row.update(mean_rx_cycles=float(np.mean([x['cycles'] for x in v])),mean_tx_cycles=float(np.mean([x['tx_cycles'] for x in v])),crc_failures=sum(x['crc']!=0 for x in v),mean_iterations=float(np.mean([x['iterations'] for x in v])))
        # Fused/Separable outputs checked for every slot by Radio.rx.
        if max(a.snr)>=20:assert all(x['tb_errors']==0 and x['crc_failures']==0 for x in rows if x['snr_db']==max(a.snr))
        libs=Path('/proc/self/maps').read_text();assert 'libcuda.so' not in libs and 'libcudart.so' not in libs and 'libvortex' in libs
        result=dict(status='passed',profile=b.PROFILE,notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest(),seed=a.seed,num_slots=a.slots,snr_db=a.snr,rows=rows,records=records,host_clock='monotonic perf_counter',host_average_seconds=ns['exec_times'])
        extra='-measurement' if b.MEAS_ENABLED else ''
        out=b.ROOT/f'notebook{extra}-simx-{a.slots}slots.json';out.write_text(json.dumps(result,indent=2)+'\n');print('NOTEBOOK_SUMMARY '+json.dumps(result),flush=True);print('OFFICIAL_NOTEBOOK_VORTEX_PASSED!',flush=True)
    finally:r.close()
if __name__=='__main__':main()
