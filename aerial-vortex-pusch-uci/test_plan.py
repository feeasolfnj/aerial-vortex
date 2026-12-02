#!/usr/bin/env python3
"""Host UCI RE descriptor stress and independent exact-position check."""
import json,os
from pathlib import Path
import numpy as np
from plan import Geometry,lengths,make_plan,resource_lists,ERASURE,STREAMS

def main():
    g=Geometry(1,1,2,(0,2,3),(1,));lens=dict(ack=4,reserved=8,csi1=4,csi2=6,sch=62)
    tx=resource_lists(g,2,lens)
    np.testing.assert_array_equal(tx['reserved'],[12,15,18,21]);np.testing.assert_array_equal(tx['ack'],[12,18]);np.testing.assert_array_equal(tx['csi1'],[0,6]);np.testing.assert_array_equal(tx['csi2'],[1,4,8]);make_plan(g,2,lens)
    rng=np.random.default_rng(20261127);valid=0;invalid=0;dmrs_var=0;two_cdm_short=0;no_data=0
    for i in range(160):
        rb=int(rng.choice([1,2,4,12,25,50,106,273]));ly=int(rng.choice([1,2,3,4]));q=int(rng.choice([2,4,6,8]));ns=int(rng.integers(5,15));dm=tuple(sorted(rng.choice(ns-1,size=int(rng.integers(1,3)),replace=False).tolist()));da=tuple(k for k in range(ns) if k not in dm);g=Geometry(rb,ly,q,da,dm)
        a=int(rng.choice([0,1,2,3,7,11,12,18,32]));c1=int(rng.choice([0,1,2,8,11,14,24,48]));c2=int(rng.choice([0,2,8,12,24,48])) if c1 else 0;data=bool(rng.integers(0,3));ksum=max(24,int(g.total*.45))
        try:lens=lengths(g,a,c1,c2,ksum,.45,alpha=int(rng.integers(0,4)),beta_ack=int(rng.integers(0,12)),beta_csi1=int(rng.integers(0,15)),beta_csi2=int(rng.integers(0,15)),data_present=data)
        except AssertionError:invalid+=1;continue
        try:resource_lists(g,a,lens)
        except AssertionError:
            # If CSI-1's remaining available RE excluding the reserved grid
            # is too small for this geometry, the descriptor must reject it.
            invalid+=1;continue
        # Only an infeasible TX allocation is rejected. A discrepancy in the
        # independent RX calculation is a test failure, not a skipped case.
        p=make_plan(g,a,lens)
        valid+=1;dmrs_var+=len(dm)>1 or min(da)<min(dm);two_cdm_short+=a<=2;no_data+=not data
        assert all(lens[k]==len(p['rx'][k]) for k in STREAMS)
        assert np.count_nonzero(p['rx']['ack']==ERASURE)==0 and np.count_nonzero(p['rx']['csi1']==ERASURE)==0
        if len(p['positions']['ack']):assert min(da[int(j)//(g.F*g.unit)] for j in p['positions']['ack'])>min(dm)
    assert valid>=110 and dmrs_var>50 and two_cdm_short>25 and no_data>30
    root=Path(os.environ.get('VORTEX_UCI_ROOT',str(Path.home() / 'vortex-pusch-uci-20261127')));r=dict(status='PASS',manual_exact_positions=True,randomized=160,valid=valid,rejected=invalid,varied_dmrs_or_pre_DMRS_data=dmrs_var,short_or_absent_ack=two_cdm_short,uci_only=no_data)
    (root/'uci-plan-tests.json').write_text(json.dumps(r,indent=2));print('UCI_DESCRIPTOR_PASS',r,flush=True)
if __name__=='__main__':main()
