#!/usr/bin/env python3
"""Extract original Aerial tables and make multicodeblock independent references."""
import hashlib,importlib.util,json,sys,re
from pathlib import Path
import numpy as np
import h5py
import profile as prof

here=Path(__file__).resolve().parent
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
ref=load('ref',here.parent/'aerial-ldpc'/'generate_vectors.py')
sym=load('sym',here.parent/'aerial-pusch-symbol'/'prepare.py')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def crc(bits,l,poly):
    r=0
    for b in bits:r=((r<<1)&((1<<l)-1))^(poly if ((r>>(l-1))^int(b))&1 else 0)
    return r
def append_crc(bits,l,poly):
    c=crc(bits,l,poly);out=np.r_[bits,np.array([(c>>(l-1-i))&1 for i in range(l)],np.uint8)];assert crc(out,l,poly)==0;return out
def main():
    sdk,out,oldfront=map(Path,sys.argv[1:4]);rb,mcs=map(int,sys.argv[4:6]);out.mkdir(parents=True,exist_ok=True)
    p=prof.from_sdk(sdk,rb,mcs);src,rows,cols,sh,edges=prof.graph(sdk,p,ref.ints)
    q=p['QM'];map_src=sdk/'cuPHY/src/cuphy/modulation_mapper/modulation_mapper.cu'
    if q==2:amp=np.array([1,-1],np.float32)/np.sqrt(2.)
    else:amp=np.array([float(x) for x in re.search(r'\brev_qam_'+str(1<<q)+r'\[\d+\]\s*=\s*\{(.*?)\}',map_src.read_text(),re.S)[1].split(',') if x.strip()],np.float32)
    # Check original Aerial values against independent nested Gray mapping.
    def gray(k):
        m=1
        for j in range(q//2-1,0,-1):m=(1<<(q//2-j))-(1-2*((k>>j)&1))*m
        return (1-2*(k&1))*m/np.sqrt(2*(2**q-1)/3)
    assert np.allclose([gray(j) for j in range(1<<(q//2))],amp,rtol=1e-7,atol=1e-8)
    def arr_line(name,values):return 'constexpr float '+name+'['+str(len(values))+']={'+','.join(f'{float(x):.10e}f' for x in values)+'};\n'
    (out/'profile.h').write_text(prof.header(p,edges)+arr_line('AMP_RX',amp)+arr_line('AMP_TX',amp.astype(np.float16).astype(np.float32)));np.array(rows+cols+sh,dtype='<u4').tofile(out/'table.bin')
    a,b,cb,kp,k,z,w,kb,n,g,re_total=[p[x] for x in ('A','B','CB','KP','K','Z','W','KB','N','G','RE')]
    nw=(g+31)//32;lut=sdk/'build-pyaerial-x86/cuPHY/src/cuphy/LUTS';l1,l2=[lut/x for x in ('GOLD_1_SEQ_LUT.h','GOLD_2_32_P_LUT.h')]
    v1,v2=sym.load_lut(l1)[:nw],sym.load_lut(l2)[:nw];assert len(v1)==len(v2)==nw
    np.column_stack((v1,v2)).astype('<u4').tofile(out/'gold_lut.bin')
    coeff=sdk/'testVectors/cuPhyChEstCoeffs.h5';suffix='' if p['FILTER_IN']==8 else '4'
    with h5py.File(coeff,'r') as f:
        for key,name in [('WFreq','wfreq'),('ShiftSeq','shift'),('UnShiftSeq','unshift')]:
            x=f[key+suffix][:]
            if x.dtype.fields:x=np.stack((x['re'],x['im']),axis=-1)[0]
            x.astype('<f4').tofile(out/(name+'.bin'))
    payload=np.random.default_rng(2026112506).integers(0,256,a//8,dtype=np.uint8)
    tb=append_crc(np.unpackbits(payload,bitorder='big'),p['TBCRC'],0x1021 if p['TBCRC']==16 else 0x864cfb)
    assert len(tb)==b;cases=[]
    for x in np.split(tb,cb):
        c=append_crc(x,24,0x800063) if cb>1 else x
        c=np.pad(c,(0,k-kp));cases.append([sum(int(x)<<i for i,x in enumerate(c[j*z:(j+1)*z])) for j in range(kb)])
    ref.Z,ref.W,ref.KB,ref.M,ref.N=z,w,kb,p['M'],n
    code=ref.references(edges,cases);np.array(ref.words(code),dtype='<u4').tofile(out/'reference-code.bin');payload.tofile(out/'reference-payload.bin')
    gold=sym.gold_reference(1234<<15,g)
    for rv in range(4):
        selected=[];offset=0
        for i,c in enumerate(code):
            bits=np.array([(v>>t)&1 for v in c for t in range(z)],np.uint8)
            # Walk the *uncompressed* circular code buffer, skipping filler positions.
            # This is independent of the compressed-buffer formula in the device code.
            start=(0,17,33,56)[rv]*z if p['BG']==1 else (0,13,25,43)[rv]*z
            pos=(np.arange((n-2)*z)+start)%((n-2)*z)+2*z
            pos=pos[(pos<kp)|(pos>=k)];circular=bits[pos];e=q*(re_total//cb+(i>=cb-(re_total%cb)))
            selected.append(circular[np.arange(e)%len(circular)].reshape(q,e//q).T.reshape(-1));offset+=e
        assert offset==g
        coded=np.concatenate(selected);scr=coded^gold
        if rv==0:coded.astype(np.uint8).tofile(out/'reference-rm.bin')
        grid=np.zeros((14,3276,2),np.float32);symbols=scr.reshape(11,p['F'],q)
        for axis in (0,1):
            idx=np.sum(symbols[...,axis::2]*(1<<np.arange(q//2)),axis=-1).astype(np.intp)
            grid[3:,:p['F'],axis]=np.array([gray(j) for j in range(len(amp))],np.float16)[idx].astype(np.float32)
        ci=((1<<17)*3*(2*41+1)+2*41)&0x7fffffff;pilot=sym.gold_reference(ci,p['F']).reshape(p['NP'],2).astype(np.float32);grid[2,:p['F']:2]=1-2*pilot
        grid.astype('<f4').tofile(out/('reference-grid.bin' if rv==0 else f'reference-grid-rv{rv}.bin'))
    tdl=sdk/'testBenches/gpu3GPPChan/src/tdl_chan_src/tdl_pdp_table.h';t=tdl.read_text().split('pdp_38901_const')[1].split('// TDL-A')[1].split('// TDL-B')[0];v=list(map(float,re.findall(r'-?\d+(?:\.\d+)?',t)));assert len(v)==46
    (out/'tdl-a.json').write_text(json.dumps(dict(delays=v[::2],powers_db=v[1::2],source=str(tdl),sha256=sha(tdl)),indent=2)+'\n')
    (out/'manifest.json').write_text(json.dumps(dict(profile=p,graph_sha256=sha(src),gold_sha256=[sha(l1),sha(l2)],qam_sha256=sha(map_src),filter_sha256=sha(coeff),reference='Independent multicodeblock GF(2) elimination and full syndrome, CRC16/24A/24B, Gold recurrence, and Gray constellation',tdl_sha256=sha(tdl)),indent=2)+'\n')
    print('GENERIC_PROFILE',json.dumps(p),flush=True)
if __name__=='__main__':main()
