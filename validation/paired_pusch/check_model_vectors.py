#!/usr/bin/env python3
"""Compare actual Vortex TX codeword/rate bits with independent Aerial .m outputs."""
import argparse
import ctypes as C
import json
import sys
from pathlib import Path
from types import SimpleNamespace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vectors", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "aerial-vortex-official-notebook"))
    import numpy as np
    import notebook_backend as b
    import importlib.util
    spec = importlib.util.spec_from_file_location("gold_ref",root/"aerial-pusch-symbol"/"prepare.py")
    sym = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sym)
    meta = json.loads((a.vectors / "meta.json").read_text())
    assert all(meta["profile"][k] == b.PROFILE[k] for k in b.PROFILE)
    n = meta["count"]
    z, cb, N, W, G, qm = [b.PROFILE[k] for k in ("Z","CB","N","W","G","QM")]
    payloads = np.fromfile(a.vectors/"payload.bin", np.uint8).reshape(n,b.A//8)
    code = np.fromfile(a.vectors/"code.bits", np.uint8).reshape(n,cb,N,z)
    rate = np.fromfile(a.vectors/"rate.bits", np.uint8).reshape(n,G)
    gold = sym.gold_reference(1234 << 15, G)
    def gray(k):
        m = 1
        for j in range(qm//2-1,0,-1):
            m = (1 << (qm//2-j)) - (1-2*((k>>j)&1))*m
        return (1-2*(k&1))*m / np.sqrt(2*(2**qm-1)/3)
    amps = np.array([gray(j) for j in range(1<<(qm//2))],np.float16).astype(np.float32)
    r = b.Radio()
    rows = []
    try:
        maps=Path("/proc/self/maps").read_text()
        assert "libcuda.so" not in maps and "libcudart.so" not in maps and "libvortex" in maps
        config = SimpleNamespace(rnti=1234,data_scid=0,dmrs_scrm_id=41,scid=0)
        for i, payload in enumerate(payloads):
            g = r.tx(i%20,config,payload)
            out = np.empty(cb*N*W,np.uint32)
            b.check(b._lib.vf_tx_code(r.h,b.ptr(out)))
            bits = np.unpackbits(out.view(np.uint8).reshape(cb,N,W*4),axis=-1,bitorder="little")[...,:z]
            code_err = int(np.count_nonzero(bits != code[i]))
            data = g[:b.F,3:14,0].T.reshape(-1)
            sent = np.empty((data.size,qm),np.uint8)
            for axis, values in enumerate((data.real,data.imag)):
                idx = np.argmin(np.abs(values[:,None]-amps[None,:]),axis=1)
                assert np.array_equal(amps[idx],values), "unexpected transmitted QAM amplitude"
                for j in range(qm//2):
                    sent[:,2*j+axis]=(idx>>j)&1
            rate_err = int(np.count_nonzero((sent.reshape(-1)^gold) != rate[i]))
            rows.append(dict(case=i,code_bits=int(code[i].size),rate_bits=G,code_bit_errors=code_err,rate_bit_errors=rate_err))
        report=dict(profile=b.PROFILE,count=n,rows=rows,code_bit_errors=sum(x["code_bit_errors"] for x in rows),
                    rate_bit_errors=sum(x["rate_bit_errors"] for x in rows),code_bits=sum(x["code_bits"] for x in rows),
                    rate_bits=n*G,source=meta["generator"],engine=meta["engine"])
        a.out.write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({k:v for k,v in report.items() if k!="rows"}),flush=True)
        if report["code_bit_errors"] or report["rate_bit_errors"]:
            raise SystemExit(1)
    finally:
        r.close()


if __name__ == "__main__":
    main()
