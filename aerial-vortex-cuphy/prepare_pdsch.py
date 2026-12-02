#!/usr/bin/env python3
"""Independent PDSCH reference: GF(2), CRC, RV0, Gold, QAM and RE order."""
import importlib.util
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('dec',here.parent/'aerial-pusch-decoder'/'prepare.py')
dec=importlib.util.module_from_spec(spec);spec.loader.exec_module(dec)

def main():
    tablepath,out=map(Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
    z=352;a=14856;kp=7464;e=13800;qm=4
    table,edges=dec.graph(tablepath,z)
    configs=[dict(name='pdsch32',seed=2026112504,slot=0,start=0,dmrs=[2,7,11],id=41,scid=0,rnti=1234,data_id=41,beta_qam=1.,beta_dmrs=1.,half=False),
             dict(name='pdsch16',seed=2026112505,slot=5,start=1,dmrs=[3,8,12],id=123,scid=1,rnti=4321,data_id=17,beta_qam=.8,beta_dmrs=1.25,half=True)]
    payloads=[];cbs=[]
    for c in configs:
        p=np.random.default_rng(c['seed']).integers(0,256,a//8,dtype=np.uint8);payloads.append(p)
        tb=dec.append_crc(np.unpackbits(p,bitorder='big'),0x864cfb)
        for v in tb.reshape(2,-1):cbs.append(np.pad(dec.append_crc(v,0x800063),(0,22*z-kp)))
    code=dec.encode(z,edges,np.array(cbs,np.uint8))
    for ii,c in enumerate(configs):
        dest=out/c['name'];dest.mkdir(exist_ok=True);payloads[ii].tofile(dest/'payload.bin')
        f=dec.rm(code[ii*2:ii*2+2],z,kp,e,qm);assert len(f)==27600
        sc=f^dec.symbol.gold_reference((c['rnti']<<15)+c['data_id'],len(f));sc=sc.reshape(-1,4).astype(np.float32)
        # Aerial rev_qam_16 constants and amplitude normalization.
        q=np.array([.316227766,.948683298],np.float32)
        vals=np.column_stack(((1-2*sc[:,0])*q[sc[:,2].astype(int)],(1-2*sc[:,1])*q[sc[:,3].astype(int)]))*np.float32(c['beta_qam'])
        grid=np.empty((14,1272,2),np.float32);grid[:]=[.25,-.125]
        valid=np.zeros((14,1272),bool);valid[c['start']:c['start']+13,:600]=True;valid[c['dmrs'],:600:2]=False
        grid[valid]=vals
        for t in c['dmrs']:
            ci=((1<<17)*(14*c['slot']+t+1)*(2*c['id']+1)+2*c['id']+c['scid'])&0x7fffffff
            g=dec.symbol.gold_reference(ci,600).reshape(300,2).astype(np.float32)
            grid[t,:600:2]=(1-2*g)*(np.float32(.707106781186547)*np.float32(c['beta_dmrs']))
        dtype='<f2' if c['half'] else '<f4';grid.astype(dtype).tofile(dest/'grid.bin')
        (dest/'fixture.json').write_text(json.dumps(c,indent=2)+'\n');print(c,flush=True)
    (out/'manifest.json').write_text(json.dumps(dict(table_sha256=hashlib.sha256(tablepath.read_bytes()).hexdigest(),reference='independent CRC, GF(2) elimination and Gold recurrence; Aerial constellation constants, allocated RE mapping'),indent=2)+'\n')

if __name__=='__main__':main()
