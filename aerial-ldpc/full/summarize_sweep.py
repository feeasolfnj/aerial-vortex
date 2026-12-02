#!/usr/bin/env python3
"""Collect verified Vortex resource-scaling logs; never fill missing results."""
import csv
import json
import re
import sys
from pathlib import Path

STAGES=("input_format_prepare","tb_crc24a","segmentation_cb_crc24b","ldpc_encode","rate_match_interleave_pack")


def fields(line):
    return dict(x.split("=",1) for x in line.split()[1:])


def read(path):
    lines=path.read_text().splitlines()
    backend,nt,batch=re.match(r"(simx|rtlsim)-nt(\d+)-b(\d+)\.log$",path.name).groups()
    c,w,t=map(int,re.match(r"c(\d+)-w(\d+)-t(\d+)$",path.parent.name).groups())
    row=dict(backend=backend,cores=c,warps=w,threads=t,block_threads=int(nt),batch=int(batch),log=str(path))
    if not any(l.startswith("PASSED!") for l in lines):
        row["status"]="failed_or_incomplete";return row
    cfg=next(fields(x) for x in lines if x.startswith("CONFIG "))
    for k in ("cores","warps","threads","block_threads","batch"):
        assert int(cfg[k])==row[k], (path,k)
    stage={x["name"]:x for x in [fields(v) for v in lines if v.startswith("STAGE ")]}
    assert tuple(stage)==STAGES and all(int(v["bit_errors"])==0 for v in stage.values())
    verify=next(fields(x) for x in lines if x.startswith("VERIFY "))
    assert verify=={"rate_selection_bit_errors":"0","final_bit_errors":"0"}
    idle=next(fields(x) for x in lines if x.startswith("IDLE_COUNTER_DELTA "))
    assert idle=={"cycles":"0","instrs":"0"}
    resident=next(fields(x) for x in lines if x.startswith("PIPELINE mode=resident "))
    assert resident["final_bit_errors"]=="0"
    profile=next(fields(x) for x in lines if x.startswith("PROFILE_TOTAL "))
    cycles=int(profile["cycles"])
    assert cycles==sum(int(x["cycles"]) for x in stage.values())
    # Multiple kernels are launched serially. Each kernel uses official
    # max-core counter semantics; sum the maxima across stages. The max of
    # accumulated core-active counters can undercount when different cores
    # execute different stages (observed in multi-core RTLsim).
    row.update(status="passed",profile_cycles=cycles,cycles_per_tb=cycles/int(batch),
               resident_max_core_cycles=int(resident["cycles"]),
               resident_instrs=int(resident["instrs"]),host_wall_ms=float(resident["host_wall_ms"]),
               ldpc_cycles=int(stage["ldpc_encode"]["cycles"]),
               stage_cycles={k:int(stage[k]["cycles"]) for k in STAGES},
               stage_instrs={k:int(stage[k]["instrs"]) for k in STAGES})
    return row


def main():
    root=Path(sys.argv[1])
    rows=sorted([read(p) for p in root.glob("c*-w*-t*/*-nt*-b*.log")],
                key=lambda r:(r["backend"],r["cores"],r["warps"],r["threads"],r["block_threads"],r["batch"]))
    bases={(r["backend"],r["batch"]):r for r in rows if r["status"]=="passed" and
           (r["cores"],r["warps"],r["threads"],r["block_threads"])==(1,4,4,16)}
    for r in rows:
        base=bases.get((r["backend"],r["batch"]))
        if r["status"]=="passed" and base:
            r["speedup_vs_default"]=base["cycles_per_tb"]/r["cycles_per_tb"]
    (root/"summary.json").write_text(json.dumps(rows,indent=2)+"\n")
    cols=["backend","cores","warps","threads","block_threads","batch","status","profile_cycles","resident_max_core_cycles","cycles_per_tb",
          "speedup_vs_default","ldpc_cycles","resident_instrs","host_wall_ms"]
    with (root/"summary.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore");wr.writeheader();wr.writerows(rows)
    for r in rows:
        if r["status"]=="passed":
            print(f"{r['backend']:7} C={r['cores']:2} W={r['warps']:2} T={r['threads']:2} B={r['block_threads']:3} "
                  f"TB={r['batch']:2} cycles/TB={r['cycles_per_tb']:10.1f} "
                  f"speedup={r.get('speedup_vs_default',0):6.3f} ldpc={r['ldpc_cycles']}")
        else: print("NOT PASSED",r["log"])


if __name__=="__main__": main()
