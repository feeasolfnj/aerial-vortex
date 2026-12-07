#!/usr/bin/env python3
"""Run the Vortex receiver on the exactly same quantized IQ as original CUDA."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vectors", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--tx-check", choices=("none", "first", "all"), default="first")
    p.add_argument("--resume", action="store_true", help="retry only unfinished inputs from a failed worker")
    a = p.parse_args()
    if not 0 <= a.worker < a.workers:
        p.error("invalid worker index")
    backend = Path(__file__).resolve().parents[2] / "aerial-vortex-official-notebook"
    sys.path.insert(0, str(backend))
    import numpy as np
    import notebook_backend as b

    meta = json.loads((a.vectors / "config.json").read_text())
    assert meta["rb"] == b.RB and meta["mcs"] == b.MCS and meta["tbs_bits"] == b.A
    files = sorted(a.vectors.glob("s*_t*.npz"))
    assert len(files) == meta["trials_per_snr"] * len(meta["snr_db"]) and (a.vectors / "COMPLETE").exists()
    a.out.mkdir(parents=True, exist_ok=True)
    own = files[a.worker::a.workers]
    part = a.out / f"part-{a.worker:03d}.jsonl"
    mode = "x"
    if a.resume and part.exists():
        completed = [json.loads(line) for line in part.read_text().splitlines()]
        byname = {x["file"]: x for x in completed}
        assert len(byname) == len(completed)
        assert set(byname) <= {x.name for x in own}
        for f in own:
            if f.name in byname:
                assert hashlib.sha256(f.read_bytes()).hexdigest() == byname[f.name]["vector_sha256"]
        own = [f for f in own if f.name not in byname]
        mode = "a"
    rx = SimpleNamespace(rnti=meta["rnti"], data_scid=meta["data_id"], scid=meta["scid"], rv=0, ndi=1)
    tx = SimpleNamespace(rnti=meta["rnti"], data_scid=meta["data_id"], scid=meta["scid"],
                         dmrs_scrm_id=meta["dmrs_id"])
    r = b.Radio()
    try:
        # Native backend correctness before consuming CUDA test fixtures.
        r.preflight()
        maps = Path("/proc/self/maps").read_text()
        assert "libcuda.so" not in maps and "libcudart.so" not in maps and "libvortex" in maps
        with part.open(mode, encoding="utf-8") as stream:
            for index, f in enumerate(own):
                with np.load(f, allow_pickle=False) as d:
                    payload = d["payload"]
                    raw = d["iq"]
                    iq = raw[..., 0].astype(np.float32) + 1j * raw[..., 1].astype(np.float32)
                    slot, snr = int(d["slot"]), float(d["snr"])
                    row = dict(file=f.name, snr_db=snr, slot=slot, bits=int(payload.size*8),
                               vector_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
                    if a.tx_check == "all" or (a.tx_check == "first" and f.stem.endswith("_t00000")):
                        generated = r.tx(slot, tx, payload)[:b.F]
                        expected = d["tx_active"]
                        assert generated.shape == expected.shape
                        row["tx_grid_re_mismatches"] = int(np.count_nonzero(generated != expected))
                        row["tx_grid_re_count"] = int(expected.size)
                        row["tx_grid_max_abs_error"] = float(np.max(np.abs(generated - expected), initial=0))
                    # Hold ground truth at host; Vortex RX receives only IQ and configuration.
                    for mode in meta["receiver_modes"]:
                        crc, decoded = r.rx(slot, rx, meta["dmrs_id"], iq, mode)
                        got, gpu = decoded[0], d[mode.lower() + "_payload"]
                        assert got.shape == gpu.shape == payload.shape
                        err = lambda x, y: int(np.unpackbits(np.bitwise_xor(x, y)).sum())
                        prefix = mode.lower()
                        row[prefix] = dict(cuda_bit_errors=err(gpu, payload), vortex_bit_errors=err(got, payload),
                                           output_bit_mismatches=err(gpu, got),
                                           cuda_crc=int(d[prefix + "_crc"]), vortex_crc=int(crc[0]))
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                if (index+1) % 10 == 0 or index+1 == len(own):
                    print(f"VORTEX_PROGRESS worker={a.worker} completed={index+1}/{len(own)}", flush=True)
    finally:
        r.close()


if __name__ == "__main__":
    main()
