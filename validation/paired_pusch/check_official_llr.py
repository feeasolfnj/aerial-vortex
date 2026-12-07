#!/usr/bin/env python3
"""Run actual MIMO stage 7 on the upstream 256-QAM HDF5 soft-demapper vector."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"aerial-vortex-mimo"))
    import h5py
    import numpy as np
    from backend import Device,Buf,qam
    path=a.sdk/"5GModel/nr_matlab/standalone/standalone_softdemapper/sym_demod_fp16_QAM256.h5"
    with h5py.File(path,"r") as h:
        v=h["sym"][()]
        x=v["re"].astype(np.float32)+1j*v["im"].astype(np.float32)
        ref=h["llr"][()].astype(np.float32).reshape(-1,8)
    # Upstream demodulate_plots.m uses QAM noise variance 2.
    # Use W=1, inverse noise variance=1/2 to isolate the actual max-log stage.
    F=len(x)
    with Device() as d:
        iq=np.zeros((2,F),np.complex64)
        iq[1]=x
        with Buf(d,iq) as rx, Buf(d,np.ones(F,np.complex64)) as w, \
             Buf(d,np.full(F,.5,np.float32)) as precision, Buf(d,qam(8)) as amps, \
             Buf(d,np.zeros(F,np.complex64)) as sym, Buf(d,np.zeros((F,8),np.float32)) as llr:
            cycles=d.launch(7,[rx,w,precision,amps,sym,llr],v=(F,1,1,1,8),work=F)
            assert np.array_equal(sym.read(),x)
            got=llr.read()
    err=got-ref
    e=float(np.sum(err.astype(np.float64)**2))
    s=float(np.sum(ref.astype(np.float64)**2))
    report=dict(source=str(path.relative_to(a.sdk)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                count=int(ref.size),symbols=F,noise_variance=2.0,cycles=cycles,
                max_abs_error=float(np.max(np.abs(err))),rmse=float(np.sqrt(e/ref.size)),
                reference_snr_db=10*np.log10(s/e) if e else None,
                sign_mismatches=int(np.count_nonzero((ref<0)!=(got<0))),
                strict_bit_equal=int(np.count_nonzero(ref==got)),
                fp16_equal=int(np.count_nonzero(ref==got.astype(np.float16).astype(np.float32))),
                note="Original HDF5 cuPHY FP16 outputs; current Vortex FP32 max-log is not the same FP16 algorithm.")
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
