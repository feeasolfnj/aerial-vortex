"""Host-only configuration and independent scalar test reference.

CSI-RS geometry follows NVIDIA Aerial 4f65f97, csirs.cuh and
cuphy_channels/csirs_tx.cpp; pilots and receiver math execute in Vortex.
No CUDA or NumPy dependency here. The native backend does not call the
scalar reference functions for its outputs.
"""
from dataclasses import dataclass
import cmath
import math


# Each group: (index of ki, offset in frequency, index of li, time offset).
# Compact representation of the 18 rows in cuPHY's symbol location table.
def groups(k, l=None, ko=None, lo=None):
    n = len(k)
    return tuple(zip(k, ko or [0]*n, l or [0]*n, lo or [0]*n))


ROWS = (
    (1, 1, 1, groups([0, 0, 0], ko=[0, 4, 8])),
    (1, 1, 1, groups([0])),
    (2, 2, 1, groups([0])),
    (4, 2, 1, groups([0, 0], ko=[0, 2])),
    (4, 2, 1, groups([0, 0], lo=[0, 1])),
    (8, 2, 1, groups([0, 1, 2, 3])),
    (8, 2, 1, groups([0, 1]*2, lo=[0, 0, 1, 1])),
    (8, 2, 2, groups([0, 1])),
    (12, 2, 1, groups(list(range(6)))),
    (12, 2, 2, groups([0, 1, 2])),
    (16, 2, 1, groups(list(range(4))*2, lo=[0]*4+[1]*4)),
    (16, 2, 2, groups(list(range(4)))),
    (24, 2, 1, groups([0, 1, 2]*4, l=[0]*6+[1]*6, lo=[0]*3+[1]*3+[0]*3+[1]*3)),
    (24, 2, 2, groups([0, 1, 2]*2, l=[0]*3+[1]*3)),
    (24, 2, 4, groups([0, 1, 2])),
    (32, 2, 1, groups(list(range(4))*4, l=[0]*8+[1]*8, lo=[0]*4+[1]*4+[0]*4+[1]*4)),
    (32, 2, 2, groups(list(range(4))*2, l=[0]*4+[1]*4)),
    (32, 2, 4, groups(list(range(4)))),
)
# Original Wt rows for the four time-domain codes (CDM8).
WT = ((1,1,1,1), (1,-1,1,-1), (1,1,-1,-1), (1,-1,-1,1))


@dataclass(frozen=True)
class Re:
    sc: int
    sym: int
    m: int
    sign: int


@dataclass(frozen=True)
class Estimate:
    port: int
    out_rb: int
    terms: tuple


@dataclass(frozen=True)
class CsiPlan:
    ports: int
    rows_out: int
    entries: tuple


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def csi_plan(c, bwp):
    """Translate one non-precoded NZP-CSI-RS into an explicit RE plan."""
    check(1 <= c.row <= 18 and 1 <= bwp <= 273, 'row/carrier')
    check(0 <= c.start_prb < bwp and 1 <= c.num_prb <= bwp-c.start_prb, 'RB range')
    check(0 <= c.symb_L0 < 14 and 0 <= c.symb_L1 < 14, 'symbol')
    check(0 <= c.idx_slot_in_frame < 320 and 0 <= c.scramb_id <= 1023, 'slot/scrambling ID')
    check(math.isfinite(c.beta) and c.beta > 0 and not c.enable_precoding, 'nonzero NZP only')
    check(len(c.freq_alloc) == 16 and all(x in (0,1) for x in c.freq_alloc), '16-bit bitmap')
    ports, nk, nl, loc = ROWS[c.row-1]
    order = nk*nl
    check(c.cdm_type == {1:0, 2:1, 4:2, 8:3}[order], 'CDM/row mismatch')
    # Python binding converts MSB-first list to uint16; the C++ setup consumes
    # set bits from the least significant end (despite the Python docstring).
    bits = [i for i,v in enumerate(reversed(c.freq_alloc)) if v]
    step = 1 if c.row in (1,2) else 4 if c.row == 4 else 2
    count = max(t[0] for t in loc)+1
    check(len(bits) >= count, 'too few bitmap bits')
    ki = [step * b for b in bits[:count]]
    # Row1 density-three, row2 density-one/half. Other rows use density one
    # or half; enforce even sized half-density spans for unambiguous output.
    check(c.freq_density in ((3,) if c.row==1 else (0,1,2)), 'density')
    rho2 = (1,1,2,6)[c.freq_density]  # 2*rho, integer arithmetic
    if rho2 == 1:
        check(c.num_prb % 2 == 0, 'half-density needs an even RB count')
    alpha2 = rho2 * (1 if ports==1 else 2)
    rbs = [rb for rb in range(c.start_prb,c.start_prb+c.num_prb)
           if rho2 != 1 or rb % 2 == c.freq_density]
    entries = []
    used = set()
    for rbi, rb in enumerate(rbs):
        for gi, (ki_idx, ko, li_idx, lo) in enumerate(loc):
            kbar = ki[ki_idx] + ko
            lbar = (c.symb_L0,c.symb_L1)[li_idx] + lo
            check(kbar >= 0 and kbar+nk <= 12 and lbar+nl <= 14, 'CSI-RS map outside PRB/slot')
            for s in range(order):
                port = 0 if c.row == 1 else gi*order+s
                out_rb = 3*rbi+gi if c.row == 1 else rbi
                terms = []
                for t in range(nl):
                    for k in range(nk):
                        sc = 12*rb+kbar+k
                        sym = lbar+t
                        m = (rb*alpha2)//2 + k + (kbar*rho2)//24
                        sign = (-1 if s&1 and k else 1)*WT[s//2][t]
                        key = (port,sym,sc)
                        check(key not in used, 'overlapping CSI-RS resource')
                        used.add(key)
                        check(m < 832, 'Gold sequence buffer exceeded')
                        terms.append(Re(sc,sym,m,sign))
                entries.append(Estimate(port,out_rb,tuple(terms)))
    rows_out = len(rbs) * (3 if c.row == 1 else 1)
    check(len(entries) == ports*rows_out, 'plan cardinality')
    return CsiPlan(ports,rows_out,tuple(entries))


def largest_prime_below(n):
    for p in range(n-1,1,-1):
        if all(p % d for d in range(2,math.isqrt(p)+1)):
            return p
    raise ValueError('no prime')


def srs_sequence_cfg(c):
    """Official notebook profile: 272 RB, comb2, 1 port, no hopping."""
    fields = (c.num_ant_ports,c.num_syms,c.num_repetitions,c.comb_size,c.config_idx,
              c.bandwidth_idx,c.frequency_position,c.frequency_shift,c.frequency_hopping,
              c.group_or_sequence_hopping,c.resource_type,c.cyclic_shift)
    check(fields==(1,1,1,2,63,0,0,0,0,0,0,0), 'unsupported SRS profile')
    check(0 <= c.sequence_id <= 1023 and 0 <= c.start_sym <14 and c.comb_offset in (0,1), 'SRS config')
    m = 272*12//2
    prime = largest_prime_below(m)
    q = (prime*(c.sequence_id%30+1)+15)//31
    return m,prime,q


def gold_reference(seed, n):
    """Direct length-31 Gold shift recurrence, independent of device LUT."""
    check(0 <= seed < 2**31, 'Gold seed')
    x1 = [1]+[0]*30
    x2 = [(seed>>i)&1 for i in range(31)]
    for i in range(1600+n-31):
        x1.append(x1[i+3]^x1[i]);x2.append(x2[i+3]^x2[i+2]^x2[i+1]^x2[i])
    return [x1[1600+i]^x2[1600+i] for i in range(n)]


def csi_seed(slot, symbol, identity):
    return ((1<<10)*(14*slot+symbol+1)*(2*identity+1)+identity)&0x7fffffff


def scalar_csi_grid(c, plan):
    """Sparse host reference grid {(port, symbol, sc): complex pilot}."""
    g = {sym: gold_reference(csi_seed(c.idx_slot_in_frame,sym,c.scramb_id),1664)
         for sym in {t.sym for e in plan.entries for t in e.terms}}
    norm = c.beta/math.sqrt(2)
    return {(e.port,t.sym,t.sc): t.sign*norm*complex(1-2*g[t.sym][2*t.m],1-2*g[t.sym][2*t.m+1])
            for e in plan.entries for t in e.terms}


def scalar_srs(c):
    m,p,q=srs_sequence_cfg(c)
    return [cmath.exp(-1j*math.pi*((q*(n%p)*((n%p)+1))%(2*p))/p) for n in range(m)]
