#!/usr/bin/env python3
"""Archive independent Aerial model vectors in a compact, custom HDF5 layout."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    with h5py.File(a.out, "x") as h:
        h.attrs["format"] = "aerial-vortex fixed-profile official-model vectors v1 (custom archive)"
        h.attrs["aerial_commit"] = "4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c"
        h.attrs["source"] = "original Aerial 5GModel add_CRC_LUT/code_block_segment/LDPC_encode/rate_match"
        for d in sorted(a.vectors.iterdir()):
            meta = json.loads((d/"meta.json").read_text())
            p, n = meta["profile"], meta["count"]
            g = h.create_group(d.name)
            g.attrs["metadata_json"] = json.dumps(meta)
            for name, file, shape in (
                ("payload", "payload.bin", (n,p["A"]//8)),
                ("clean_code", "code.bits", (n,p["CB"],p["N"],p["Z"])),
                ("rate_matched", "rate.bits", (n,p["G"]))):
                raw=(d/file).read_bytes()
                v=np.frombuffer(raw,np.uint8).reshape(shape)
                if name != "payload":
                    assert np.all(v <= 1)
                ds=g.create_dataset(name,data=v,compression="gzip",shuffle=True)
                ds.attrs["sha256_uncompressed"] = hashlib.sha256(raw).hexdigest()
    print(a.out)


if __name__ == "__main__":
    main()
