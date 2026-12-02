#!/usr/bin/env python3
import hashlib,importlib.util,json,re,sys
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
ref=load('ldpc_ref',here.parent/'aerial-ldpc'/'generate_vectors.py')
sym=load('symbol_ref',here.parent/'aerial-pusch-symbol'/'prepare.py')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def crc16(bits):
    r=0
    for b in bits:r=((r<<1)&65535)^(0x1021 if ((r>>15)^int(b))&1 else 0)
    return r
def main():
    sdk,out,oldfront,oldsym=map(Path,sys.argv[1:5]);out.mkdir(parents=True,exist_ok=True);p=sdk/'cuPHY/src/cuphy/error_correction/nrLDPC.cuh';text=p.read_text()
    def arr(name):return ref.ints(re.search(r'\b'+name+r'\[[^\]]+\]\s*=\s*\{(.*?)\};',text,re.S)[1])
    rows=arr('bg2_csr_row_array');cols=arr('bg2_csr_col_array');sec=text[text.index('bg2_shift_Z[NUM_Z_TABLES]'):]
    sh=ref.ints(re.search(r'\{\s*/\*\s*iLS = 0, Z = 256\s*\*/(.*?)\}',sec,re.S)[1]);assert len(rows)==43 and rows[-1]==len(cols)==len(sh)==197
    edges=[list(zip(cols[rows[r]:rows[r+1]],sh[rows[r]:rows[r+1]])) for r in range(42)]
    assert all(len({c for c,s in ee})==len(ee) and all(0<=s<256 for c,s in ee) for ee in edges)
    np.array(rows+cols+sh,dtype='<u4').tofile(out/'table.bin');(out/'gold_lut.bin').write_bytes((oldsym/'gold_lut.bin').read_bytes()[:413*8]);
    for f in ('wfreq.bin','shift.bin','unshift.bin'):(out/f).write_bytes((oldfront/f).read_bytes())
    payload=np.random.default_rng(2026112506).integers(0,256,309,dtype=np.uint8);b=np.unpackbits(payload,bitorder='big');c=crc16(b)
    b=np.r_[b,np.array([(c>>(15-i))&1 for i in range(16)],np.uint8)];assert crc16(b)==0
    cb=np.pad(b,(0,72));ref.Z=256;ref.W=8;ref.KB=10;ref.M=42;ref.N=52
    columns=[sum(int(x)<<i for i,x in enumerate(cb[j*256:(j+1)*256])) for j in range(10)];code=ref.references(edges,[columns])[0];bits=np.array([(v>>t)&1 for v in code for t in range(256)],np.uint8)
    np.packbits(bits,bitorder='little').tofile(out/'reference-code.bin');payload.tofile(out/'reference-payload.bin')
    selected=np.r_[bits[512:2488],bits[2560:]];assert len(selected)==12728
    coded=selected[np.arange(13200)%len(selected)].reshape(2,6600).T.reshape(-1);scr=coded^sym.gold_reference((1234<<15),13200)
    grid=np.zeros((14,3276,2),np.float32);q=np.float32(np.float16(1/np.sqrt(2)));grid[3:,:600]=(1-2*scr.reshape(11,600,2).astype(np.float32))*q
    ci=((1<<17)*(14*0+3)*(2*41+1)+2*41)&0x7fffffff;pilot=sym.gold_reference(ci,600).reshape(300,2).astype(np.float32);grid[2,:600:2]=1-2*pilot
    grid.astype('<f4').tofile(out/'reference-grid.bin')
    tdl=sdk/'testBenches/gpu3GPPChan/src/tdl_chan_src/tdl_pdp_table.h';t=tdl.read_text().split('pdp_38901_const')[1].split('// TDL-A')[1].split('// TDL-B')[0];v=list(map(float,re.findall(r'-?\d+(?:\.\d+)?',t)));assert len(v)==46
    (out/'tdl-a.json').write_text(json.dumps(dict(delays=v[::2],powers_db=v[1::2],source=str(tdl),sha256=sha(tdl)),indent=2)+'\n')
    (out/'manifest.json').write_text(json.dumps(dict(graph_sha256=sha(p),bg=2,Z=256,A=2472,B=2488,K=2560,G=13200,usable=12728,reference='Independent GF(2) elimination and full syndrome, CRC16 and Gold recurrence',tdl_sha256=sha(tdl)),indent=2)+'\n')
    print('BG2_REFERENCE ready; G=13200, 472 repeated rate positions; 23 TDL-A taps')
if __name__=='__main__':main()
