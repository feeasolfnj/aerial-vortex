#!/usr/bin/env python3
"""Aggregate paired payload BER / TB error rate, including Wilson 95% intervals."""
import argparse
import csv
import json
import math
from pathlib import Path


def wilson(k, n):
    z = 1.959963984540054
    q = k / n
    den = 1 + z*z/n
    c = (q + z*z/(2*n))/den
    s = z*math.sqrt(q*(1-q)/n + z*z/(4*n*n))/den
    return max(0, c-s), min(1, c+s)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vectors", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads((a.vectors / "config.json").read_text())
    rows = [json.loads(line) for f in sorted(a.results.glob("part-*.jsonl"))
            for line in f.read_text().splitlines()]
    if not rows:
        raise RuntimeError("no result rows")
    expected = {x.name for x in a.vectors.glob("s*_t*.npz")}
    names = [x["file"] for x in rows]
    if set(names) != expected or len(set(names)) != len(names):
        raise RuntimeError("missing or duplicated paired results")
    result = []
    for snr in cfg["snr_db"]:
        s = [x for x in rows if x["snr_db"] == snr]
        assert len(s) == cfg["trials_per_snr"]
        for mode in cfg["receiver_modes"]:
            m = mode.lower()
            n = len(s)
            bits = sum(x["bits"] for x in s)
            out = dict(rb=cfg["rb"], mcs=cfg["mcs"], channel=cfg["channel"], snr_db=snr,
                       receiver=mode, trials=n, bits=bits)
            for target in ("cuda", "vortex"):
                err = sum(x[m][target+"_bit_errors"] for x in s)
                tb_err = sum(x[m][target+"_bit_errors"] > 0 for x in s)
                crc = sum(x[m][target+"_crc"] != 0 for x in s)
                lower, upper = wilson(tb_err, n)
                out.update({target+"_bit_errors": err, target+"_ber": err/bits,
                            target+"_tb_errors": tb_err, target+"_bler": tb_err/n,
                            target+"_bler_lo": lower, target+"_bler_hi": upper,
                            target+"_crc_failures": crc})
            out["cuda_only_tb_fail"] = sum(x[m]["cuda_bit_errors"] > 0 and x[m]["vortex_bit_errors"] == 0 for x in s)
            out["vortex_only_tb_fail"] = sum(x[m]["vortex_bit_errors"] > 0 and x[m]["cuda_bit_errors"] == 0 for x in s)
            out["differing_payloads"] = sum(x[m]["output_bit_mismatches"] > 0 for x in s)
            out["output_bit_mismatches"] = sum(x[m]["output_bit_mismatches"] for x in s)
            result.append(out)
    tx = [x for x in rows if "tx_grid_re_mismatches" in x]
    report = dict(config=cfg, received_vectors=len(rows), tx_grid_cases=len(tx),
                  tx_grid_re_count=sum(x["tx_grid_re_count"] for x in tx),
                  tx_grid_re_mismatches=sum(x["tx_grid_re_mismatches"] for x in tx),
                  tx_grid_max_abs_error=max((x["tx_grid_max_abs_error"] for x in tx), default=None),
                  rows=result)
    (a.results / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with (a.results / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
