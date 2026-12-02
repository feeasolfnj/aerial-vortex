#!/usr/bin/env python3
"""Run actual installed Aerial SRS / CSI-RS notebook cells with Vortex backend."""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import List
import re
import os
import numpy as np
import backend as b
from geometry import csi_plan,scalar_csi_grid,scalar_srs
from test_geometry import csi_config,srs_config


def config_classes(path,names,ns):
    tree=ast.parse(path.read_text());classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names];assert {x.name for x in classes}==set(names)
    exec(compile(ast.Module(body=classes,type_ignores=[]),str(path),'exec'),ns)


def nmse(a,b):
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return float(np.sum(np.abs(a-b)**2)/max(1e-20,np.sum(np.abs(b)**2)))


def preflight(native):
    # Independent references: full grid with nonzero guard, varying pilots and
    # fixed distinct channels; catch wrong Gold, CDM sign, ordering or port.
    for row in range(1,19):
        c=csi_config(row,start_prb=2,num_prb=4);p=csi_plan(c,12)
        grid=np.zeros((144,14,p.ports),np.complex64);grid[-1,-1,:]=.17-.04j
        ref=grid.copy();sparse=scalar_csi_grid(c,p)
        for (port,sym,sc),v in sparse.items():ref[sc,sym,port]=v
        tx=native.csi_tx(c,12,grid);np.testing.assert_allclose(tx,ref,rtol=1e-6,atol=3e-7)
        h=np.array([[.5+.031*k+.11j,.3+.013*k-.07j] for k in range(p.ports)],dtype=np.complex64)
        y=np.einsum('fsp,pr->fsr',tx,h);est=native.csi_rx(c,12,y)
        np.testing.assert_allclose(est,np.broadcast_to(h[None,:,:],est.shape),rtol=2e-5,atol=2e-6)
        print(f'CSI PREFLIGHT row={row} full_grid_and_flat_channel=PASS',flush=True)
    c=srs_config();g=native.srs_tx(c);r=np.zeros_like(g);r[:3264:2,13,0]=np.array(scalar_srs(c),np.complex64)
    np.testing.assert_allclose(g,r,atol=6e-4,rtol=6e-4)
    hh=np.array([.7+.2j,.9-.25j,.5+.1j,.8-.4j],np.complex64);y=g[:,13:14,:]*hh[None,None,:]
    res=native.srs_rx(c,4,y)
    # Independent direct complex matrix implementation using official filter
    # coefficients and actual receiver-grid quantization. No device reference
    # data is injected into the backend.
    seq=np.array(scalar_srs(c),np.complex64);i=b.fp16_grid(y)[ :3264:2,0,:].T*seq.conj()[None,:]
    i=i.reshape(4,68,24);w=np.fromfile(b.ASSETS/'srs_wide.bin','<c8').reshape(24,24);n=np.fromfile(b.ASSETS/'srs_narrow.bin','<c8').reshape(24,24)
    wide=np.einsum('kj,rbj->rbk',w,i);z=np.sum(wide[:,:,1:]*wide[:,:,:-1].conj(),axis=(0,2));ramp=np.angle(z)/2
    corrected=i*np.exp(-2j*ramp[None,:,None]*np.arange(24)[None,None,:]);est=np.einsum('kj,rbj->rbk',n,corrected).reshape(4,136,12).mean(axis=-1).T[...,None]
    np.testing.assert_allclose(res.ch_est,est,atol=2e-4,rtol=2e-4)
    print('SRS PREFLIGHT ZC/full grid + wide/delay/narrow/PRG reference=PASS',flush=True)


def run_one(sdk,name,plot=False):
    nb=sdk/'pyaerial/notebooks'/name
    cells=[''.join(x['source']) for x in json.loads(nb.read_text())['cells'] if x['cell_type']=='code'];assert len(cells)==7
    @dataclass
    class SlotConfig:pass
    ns=dict(np=np,cp=np,dataclass=dataclass,List=List,SlotConfig=SlotConfig,__name__='__main__')
    for n in ('CudaStream','TdlChannelConfig','CdlChannelConfig','FadingChannel','CsiRsTx','CsiRsRx','SrsTx','SrsRx'):ns[n]=getattr(b,n)
    src=sdk/'pyaerial/src/aerial/phy5g';srs='srs' in name and 'csi' not in name
    cfg_names=['SrsConfig','SrsTxConfig','SrsRxUeConfig','SrsRxCellConfig','SrsRxConfig'] if srs else ['CsiRsConfig','CsiRsTxConfig','CsiRsRxConfig']
    path=src/('srs/srs_api.py' if srs else 'csirs/csirs_api.py');config_classes(path,cfg_names,ns)
    cell1,n=re.subn(r'(?m)^channel_type\s*=.*$', 'channel_type = "tdl"',cells[1]);assert n==1
    exec(compile(cell1,str(nb)+':1','exec'),ns)
    for i in range(2,6):exec(compile(cells[i],str(nb)+f':{i}','exec'),ns)
    if srs:
        e=ns['srs_report'][0].ch_est;assert e.shape==(136,4,1)
        ref=ns['cfr'][6+np.arange(0,272*12,24),0,:][...,None]
        metrics=dict(nmse_to_original_plot_cfr=nmse(e,ref),estimates=list(e.shape))
    else:
        c=ns['csirs_configs'][0];p=csi_plan(c,ns['num_prb']);e=ns['ch_est'];assert e.shape==(273,8,2)
        ref=np.empty_like(e);cfr=ns['cfr']
        for entry in p.entries:ref[entry.out_rb,entry.port,:]=np.mean([cfr[t.sc,t.sym,entry.port,:] for t in entry.terms],axis=0)
        metrics=dict(nmse_to_pilot_locations=nmse(e,ref),estimates=list(e.shape))
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        ns['plt']=plt;exec(compile(cells[6],str(nb)+':6','exec'),ns)
        for no in plt.get_fignums():plt.figure(no).savefig(b.ROOT/f'{nb.stem}-{no}.png')
        plt.close('all')
    return dict(notebook=name,sha256=hashlib.sha256(nb.read_bytes()).hexdigest(),executed_cells=[1,2,3,4,5]+([6] if plot else []),parameter_override={'channel_type':'tdl'},metrics=metrics)


def main():
    p=argparse.ArgumentParser();p.add_argument('--sdk',type=Path,required=True);p.add_argument('--selftest-only',action='store_true');p.add_argument('--plot',action='store_true');a=p.parse_args()
    native=b.Native();b.install(native)
    try:
        preflight(native);results=[]
        if not a.selftest_only:
            for name in ('example_srs_tx_rx.ipynb','example_csi_rs_tx_rx.ipynb'):
                obj=run_one(a.sdk,name,a.plot);results.append(obj);print('OFFICIAL_RS '+json.dumps(obj),flush=True)
        libs=Path('/proc/self/maps').read_text();assert 'libcuda.so' not in libs and 'libcudart.so' not in libs and 'libvortex' in libs
        out=dict(status='passed',driver=os.environ.get('VORTEX_DRIVER'),preflight=True,notebooks=results,records=native.records)
        (b.ROOT/('reference-signals-'+str(out['driver'])+'.json')).write_text(json.dumps(out,indent=2)+'\n')
        print('VORTEX_REFERENCE_SIGNALS_PASSED!',flush=True)
    finally:native.close()

if __name__=='__main__':main()
