#!/usr/bin/env python3
"""Host-only tests for resource geometry; not Vortex simulation evidence."""
from types import SimpleNamespace as N
import unittest
import math

from geometry import ROWS,csi_plan,csi_seed,gold_reference,scalar_csi_grid,scalar_srs,srs_sequence_cfg


def csi_config(row=6,**kw):
    nk,nl=ROWS[row-1][1:3];loc=ROWS[row-1][3];count=max(x[0] for x in loc)+1
    v=dict(row=row,start_prb=1,num_prb=6,symb_L0=2,symb_L1=8,freq_density=3 if row==1 else 2,
           scramb_id=41,idx_slot_in_frame=7,cdm_type={1:0,2:1,4:2,8:3}[nk*nl],beta=.75,
           enable_precoding=False,freq_alloc=[0]*(16-count)+[1]*count)
    v.update(kw);return N(**v)

def srs_config(**kw):
    d=dict(num_ant_ports=1,num_syms=1,num_repetitions=1,comb_size=2,config_idx=63,bandwidth_idx=0,
           frequency_position=0,frequency_shift=0,frequency_hopping=0,group_or_sequence_hopping=0,
           resource_type=0,cyclic_shift=0,sequence_id=0,start_sym=13,comb_offset=0,periodicity=1,offset=0)
    d.update(kw);return N(**d)

class GeometryTests(unittest.TestCase):
    def test_official_row6(self):
        c=csi_config(start_prb=0,num_prb=273,symb_L0=0,scramb_id=0,idx_slot_in_frame=0,beta=1,
                     freq_alloc=[0]*4+[1]*12)
        p=csi_plan(c,273);self.assertEqual((p.ports,p.rows_out,len(p.entries)),(8,273,2184))
        self.assertEqual([(t.sc,t.sym,t.m,t.sign) for t in p.entries[0].terms],[(0,0,0,1),(1,0,1,1)])
        self.assertEqual([(t.sc,t.sym,t.m,t.sign) for t in p.entries[7].terms],[(6,0,0,1),(7,0,1,-1)])
        self.assertEqual(p.entries[-1].terms[-1].sc,272*12+7)
        self.assertEqual(p.entries[-1].terms[-1].m,545)

    def test_all_18_rows_orthogonality_and_recovery(self):
        for row in range(1,19):
            with self.subTest(row=row):
                c=csi_config(row);p=csi_plan(c,20);g=scalar_csi_grid(c,p)
                h=[complex(.24+.031*x,-.11+.013*x) for x in range(p.ports)]
                y={}
                for (port,sym,sc),v in g.items():y[(sym,sc)]=y.get((sym,sc),0)+v*h[port]
                for e in p.entries:
                    z=sum(y[(t.sym,t.sc)]*g[(e.port,t.sym,t.sc)].conjugate() for t in e.terms)/(len(e.terms)*c.beta**2)
                    self.assertAlmostEqual(abs(z-h[e.port]),0,places=12)
                self.assertTrue(all(abs(abs(x)-c.beta)<1e-12 for x in g.values()))

    def test_half_density_and_guard(self):
        for d in (0,1):
            p=csi_plan(csi_config(freq_density=d),20)
            self.assertEqual((p.rows_out,p.ports),(3,8))
            self.assertTrue(all((t.sc//12)%2==d for e in p.entries for t in e.terms))
        for c in (csi_config(num_prb=21),csi_config(cdm_type=0),csi_config(freq_alloc=[0]*16),
                  csi_config(row=18,symb_L0=13),csi_config(beta=0),csi_config(enable_precoding=True)):
            with self.assertRaises(ValueError):csi_plan(c,20)

    def test_gold_seed_and_prefix(self):
        self.assertEqual(csi_seed(0,0,0),1024)
        s=csi_seed(17,7,41);self.assertEqual(s,(1<<10)*(14*17+8)*83+41)
        a=gold_reference(s,1664);self.assertEqual(len(a),1664);self.assertEqual(a[:64],gold_reference(s,64));self.assertNotEqual(a,gold_reference(s+1,1664))

    def test_srs_reference(self):
        c=srs_config();n,p,q=srs_sequence_cfg(c);self.assertEqual(n,1632);self.assertEqual(p,1627);self.assertEqual(q,52)
        s=scalar_srs(c);self.assertEqual(len(s),n);self.assertEqual(s[0],s[p]);self.assertTrue(all(abs(abs(v)-1)<1e-12 for v in s))
        # ZC phase accumulation modulo 2p agrees with independent adjacent ratio.
        for i in range(p-1):
            phi=-2*math.pi*q*(i+1)/p;z=complex(math.cos(phi),math.sin(phi))
            self.assertLess(abs(s[i+1]*s[i].conjugate()-z),1e-9)
        self.assertNotEqual(s,scalar_srs(srs_config(sequence_id=13)))
        with self.assertRaises(ValueError):srs_sequence_cfg(srs_config(cyclic_shift=1))

if __name__=='__main__':unittest.main(verbosity=2)
