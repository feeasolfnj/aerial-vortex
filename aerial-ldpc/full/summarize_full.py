#!/usr/bin/env python3
"""Validate and summarize all paired full-encoding measurements."""
import json
import statistics
import sys
from pathlib import Path

STAGES=("input_format_prepare","tb_crc24a","segmentation_cb_crc24b","ldpc_encode","rate_match_interleave_pack")


def fields(line):
    return dict(x.split("=",1) for x in line.split()[1:])


def read(path, negative=False):
    lines=path.read_text().splitlines()
    stages={x["name"]:x for x in [fields(v) for v in lines if v.startswith("STAGE ")]}
    assert tuple(stages)==STAGES
    total=next(fields(x) for x in lines if x.startswith("PROFILE_TOTAL "))
    idle=next(fields(x) for x in lines if x.startswith("IDLE_COUNTER_DELTA "))
    assert idle=={"cycles":"0","instrs":"0"}
    for metric in ("cycles","instrs"):
        assert int(total[metric])==sum(int(x[metric]) for x in stages.values())
    verify=next(fields(x) for x in lines if x.startswith("VERIFY "))
    if negative:
        assert verify=={"rate_selection_bit_errors":"1","final_bit_errors":"1"}
        assert any(x.startswith("FAILED!") for x in lines)
        return {"negative_correctly_rejected":True}
    assert all(int(s["bit_errors"])==0 for s in stages.values())
    assert verify=={"rate_selection_bit_errors":"0","final_bit_errors":"0"}
    assert any(x.startswith("PASSED!") for x in lines)
    pipeline={x["mode"]:x for x in [fields(v) for v in lines if v.startswith("PIPELINE ")]}
    assert set(pipeline)=={"resident","host_io"}
    assert all(int(p["final_bit_errors"])==0 for p in pipeline.values())
    return {"stages":stages,"profile_total":total,"pipeline":pipeline}


def main():
    root=Path(sys.argv[1]); summary={}
    for backend in ("simx","rtlsim"):
        summary[backend]={}
        for variant,suffix in (("bitwise",""),("packed","-packed")):
            rows=[read(root/f"{backend}-seed{seed}{suffix}.log") for seed in (20261022,42,0)]
            neg=read(root/f"{backend}-negative{suffix}.log",negative=True)
            stages={name:{m:statistics.median([float(r["stages"][name][m]) for r in rows])
                          for m in ("cycles","instrs","host_launch_sync_ms")} for name in STAGES}
            totals={m:statistics.median([int(r["profile_total"][m]) for r in rows]) for m in ("cycles","instrs")}
            pipelines={mode:{m:statistics.median([float(r["pipeline"][mode][m]) for r in rows])
                       for m in ("cycles","instrs","host_wall_ms")} for mode in ("resident","host_io")}
            summary[backend][variant]={"stages":stages,"profile_total":totals,"pipeline":pipelines,
                                       "positive_passed":len(rows),**neg}
    for backend in summary:
        a,b=summary[backend].values()
        rate0,rate1=(a["stages"][STAGES[-1]]["cycles"],b["stages"][STAGES[-1]]["cycles"])
        c0,c1=(a["pipeline"]["resident"]["cycles"],b["pipeline"]["resident"]["cycles"])
        summary[backend]["packed_vs_bitwise_pct"]={"rate_cycle_reduction":100*(1-rate1/rate0),
                                                   "resident_cycle_reduction":100*(1-c1/c0)}
    (root/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    for backend in summary:
        for variant in ("bitwise","packed"):
            x=summary[backend][variant]
            print(backend,variant,[int(x["stages"][n]["cycles"]) for n in STAGES],x["profile_total"],x["pipeline"])
        print(summary[backend]["packed_vs_bitwise_pct"])


if __name__=="__main__":
    main()
