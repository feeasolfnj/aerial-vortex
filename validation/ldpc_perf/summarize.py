#!/usr/bin/env python3
"""Verify paired benchmark runs and summarize raw SimX counters."""
from pathlib import Path
import re
import sys
from collections import defaultdict


def fields(line):
    return {k: int(v) if v.isdigit() else v for k, v in re.findall(r'(\w+)=([^\s]+)', line)}


def collect(path, prefix):
    return [fields(line) for line in path.read_text(encoding='utf-8').splitlines() if line.startswith(prefix+' ')]


def pct(n, d):
    return 100*n/d if d else None


def row(d, warps, threads, width):
    c = d['core_cycles']
    return [d['cycles'], d['instrs'], pct(d['active_warps'], c*warps),
            pct(d['issued_threads'], d['issued_warps']*threads), pct(d['sched_idle'], c),
            pct(d['stall_scrb'], c*width), pct(d['stall_alu'], c*width), pct(d['stall_lsu'], c*width),
            pct(d['icache_reads']-d['icache_miss'],d['icache_reads']),
            pct(d['dcache_reads']-d['dcache_miss_r'],d['dcache_reads']),
            pct(d['dcache_writes']-d['dcache_miss_w'],d['dcache_writes']),
            pct(d['divergence'],d['branches']), d['load_lt']/d['loads'] if d['loads'] else None,
            d['dcache_bank_st'],d['lmem_bank_st']]


root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'evidence'
for topo in ('c1-w4-t4', 'c2-w4-t32'):
    previous = None
    for r in range(1,4):
        a=root/f'full-{topo}-base-{r}.log'
        b=root/f'full-{topo}-detail-{r}.log'
        for p in (a,b):
            assert 'PASSED! total_bit_errors=0' in p.read_text(encoding='utf-8'),p
        sa=collect(a,'STAGE'); sb=collect(b,'STAGE'); ds=collect(b,'DETAIL'); cfg=collect(b,'DETAIL_CONFIG')[0]
        assert len(sa)==len(sb)==len(ds)==5
        for x,y,z in zip(sa,sb,ds):
            assert x['name']==y['name']==z['name'] and x['cycles']==y['cycles'] and x['instrs']==y['instrs']
            assert x['bit_errors']==y['bit_errors']==0
            z.update(cycles=y['cycles'], instrs=y['instrs'])
        assert collect(a,'PROFILE_TOTAL')==collect(b,'PROFILE_TOTAL')
        assert collect(a,'IDLE_COUNTER_DELTA')==collect(b,'IDLE_COUNTER_DELTA')==[{'cycles':0,'instrs':0}]
        if previous is not None:
            assert ds==previous, (topo,r,'counter samples changed')
        previous=ds
    total=defaultdict(int)
    for d in previous:
        for k,v in d.items():
            if k!='name': total[k]+=v
    print('\n'+topo)
    print('stage | cycles | instrs | occupancy% | simt% | idle% | scrb% | alu% | lsu% | icache% | dcache read% | dcache write% | div% | load cyc | dcache bank st | lmem bank st')
    for name,d in [(d['name'],d) for d in previous]+[('total',total)]:
        vals=row(d,cfg['warps'],cfg['threads'],cfg['issue_width'])
        print(name+' | '+' | '.join(f'{v:.2f}' if isinstance(v,float) else '-' if v is None else str(v) for v in vals))
print('\nAll 12 full runs passed; each topology has 3 identical counter repetitions and equal stage cycles/instructions with/without profiling.')
