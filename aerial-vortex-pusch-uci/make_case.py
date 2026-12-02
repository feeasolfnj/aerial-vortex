#!/usr/bin/env python3
import sys,json,subprocess,hashlib,os
from pathlib import Path
import numpy as np
from plan import CASES,FIELDS,CSI2_TABLE,from_profile,make_plan
HERE=Path(__file__).resolve().parent
MIMO=HERE.parent/'aerial-vortex-mimo'
sys.path.insert(0,str(MIMO))
import prepare as base

def main():
    name=sys.argv[1];root=Path(sys.argv[2]);s=CASES[name];out=root/name;out.mkdir(parents=True,exist_ok=True)
    p=base.profile(s['rb'],s['mcs'],s['layers']);g,kw,lens=from_profile(p,s);plan=make_plan(g,s['ack'],lens)
    args=[sys.executable,str(MIMO/'prepare.py'),str(out),str(s['rb']),str(s['mcs']),str(s['layers'])]
    if s['data_present']:args.append(str(lens['sch']))
    subprocess.run(args,check=True)
    lut=base.SDK/'build-pyaerial-x86/cuPHY/src/cuphy/LUTS';files=[lut/x for x in ('GOLD_1_SEQ_LUT.h','GOLD_2_32_P_LUT.h')];nw=(g.total+31)//32
    arr=[base.sym.load_lut(f)[:nw] for f in files];assert all(len(x)==nw for x in arr);np.column_stack(arr).astype('<u4').tofile(out/'gold_full.bin')
    rng=np.random.default_rng(20261127+sum(ord(x) for x in name));ack=np.ones(s['ack'],np.uint8);c1=rng.integers(0,2,s['csi1'],dtype=np.uint8);c2=rng.integers(0,2,s['csi2'],dtype=np.uint8)
    if len(ack)==2:ack[1]=0
    if len(c1)==1:c1[0]=1
    if s.get('dynamic'):
        v=s['field_index'];assert CSI2_TABLE[v]==s['csi2'];digits=[(v>>j)&1 for j in (2,1,0)];k=0
        for off,n in FIELDS:c1[off:off+n]=digits[k:k+n];k+=n
    sources=[base.SDK/'5GModel/nr_matlab/pxsch'/x for x in ('rateMatchSeqLenTx.m','compute_uciOnPuschMux_descriptor.m','uciUlschMultiplexing.m','scramble_uci_pusch.m','uciUlschDemuxDescram.m','uciUlschDemuxDescram_part2.m')]
    sources+=[base.SDK/'5GModel/nr_matlab/standalone/standalone_simplex/simplexEncode.m',base.SDK/'cuPHY/src/cuphy/uci_on_pusch/uciOnPusch_csi2Ctrl.cu']
    result=dict(name=name,spec=s,lengths=lens,geometry=dict(rb=g.rb,layers=g.layers,qm=g.qm,nre=g.nre,total_bits=g.total,data=list(g.data),dmrs=list(g.dmrs)),base_profile=p,punctured=plan['erased'],uci_payloads=dict(ack=ack.tolist(),csi1=c1.tolist(),csi2=c2.tolist()),source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
    (out/'case.json').write_text(json.dumps(result,indent=2));print('PUSCH_UCI_CASE',name,lens,plan['erased'],flush=True)
if __name__=='__main__':main()
