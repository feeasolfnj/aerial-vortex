#!/usr/bin/env python3
"""Generate device constants from the installed (not a downloaded fixture) Aerial tree."""
import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import h5py
import numpy as np
from geometry import ROWS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initializer(source, name):
    start = source.index(name)
    fragment = source[start:].split('=',1)[1].split(';',1)[0]
    fragment = re.sub(r'/\*.*?\*/|//[^\n]*', '', fragment, flags=re.S)
    return ast.literal_eval(fragment.strip().replace('{','[').replace('}',']'))


def main():
    p=argparse.ArgumentParser();p.add_argument('sdk',type=Path);p.add_argument('coeff',type=Path)
    p.add_argument('gold_lut',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    csih=a.sdk/'cuPHY/src/cuphy/csirs/csirs.cuh';src=csih.read_text()
    full=initializer(src,'constRowDataCsirs');assert len(full)==18
    for x,y in zip(full,ROWS):
        ports,ng,nk,nl,ki,ko,li,lo,cdm=x
        # C aggregate initialization implicitly zero-fills shorter arrays.
        pad=lambda a:(a+[0]*ng)[:ng]
        assert (ports,nk,nl,tuple(zip(pad(ki),pad(ko),pad(li),pad(lo))))==y, (x,y)
        assert ng==len(ki) and (pad(cdm)==[0]*ng if ports==1 else pad(cdm)==list(range(ng)))
    srs=a.sdk/'cuPHY/src/cuphy/srstx/srstx_tf_signal.cu';srst=srs.read_text()
    bw=initializer(srst,'SRS_BW_TABLE');assert bw[63][0:2]==[272,1]
    with h5py.File(a.coeff,'r') as f:
        for part in ('wide','narrow'):
            key=f'W_comb2_nPorts1_{part}';x=np.array(f[key]).T
            if x.dtype.fields:
                x=x['re'].astype(np.float32)+1j*x['im'].astype(np.float32)
            x=np.asarray(x,dtype=np.complex64)
            assert x.shape==(24,24) and np.isfinite(x).all(), (key,x.shape)
            # Aerial stores coefficients with half precision. The actual
            # arithmetic in the Vortex implementation accumulates in FP32.
            z=x.real.astype(np.float16).astype(np.float32)+1j*x.imag.astype(np.float16).astype(np.float32)
            np.asarray(z,dtype='<c8',order='C').tofile(out/f'srs_{part}.bin')
        focc=np.asarray(f['focc_table_comb2']).T
        if focc.dtype.fields:focc=focc['re'].astype(np.float32)+1j*focc['im'].astype(np.float32)
        assert focc.shape==(8,8) and np.allclose(focc[0],1,atol=1e-4), 'single zero-CS FOCC must be one'
    gold=a.gold_lut.read_bytes();assert len(gold)>=52*8;(out/'gold_lut.bin').write_bytes(gold[:52*8])
    tdl=a.sdk/'testBenches/gpu3GPPChan/src/tdl_chan_src/tdl_pdp_table.h'
    table=tdl.read_text().split('pdp_38901_const')[1]
    profiles={}
    for name,end,n in [('A','B',23),('B','C',23),('C','D',24)]:
        part=table.split('// TDL-'+name,1)[1].split('// TDL-'+end,1)[0]
        v=list(map(float,re.findall(r'-?\d+(?:\.\d+)?',part)));assert len(v)==2*n,(name,len(v))
        profiles[name]={'delays':v[::2],'powers_db':v[1::2]}
    (out/'tdl_profiles.json').write_text(json.dumps(profiles,indent=2)+'\n')
    (out/'manifest.json').write_text(json.dumps(dict(csi_rows=18,csi_header_sha256=sha(csih),srs_source_sha256=sha(srs),coeff_sha256=sha(a.coeff),gold_lut_sha256=sha(a.gold_lut),tdl_sha256=sha(tdl)),indent=2)+'\n')
    print('Original CSI-RS 18-row table, SRS filters, bandwidth and Gold/TDL assets verified.')


if __name__=='__main__':main()
