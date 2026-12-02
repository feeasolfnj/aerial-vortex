#!/usr/bin/env python3
"""Create a multi-layer single-codeword PUSCH coding profile from upstream utility.

The common existing coding kernels are recompiled for these profiles with
38.212 Qm*layers CB allocation, including unequal E. Independent GF(2) references.
"""
import ast,hashlib,importlib.util,json,math,os,re,sys
from pathlib import Path
import numpy as np
from backend import qam
from test_mimo import gold

HERE=Path(__file__).resolve().parent
SDK=Path(os.environ.get('AERIAL_SDK',str(Path.home() / 'aerial-cuda-accelerated-ran')))
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
prof=load('mimo_graph',HERE.parent/'aerial-vortex-official-notebook'/'profile.py')
ref=load('mimo_gf2',HERE.parent/'aerial-ldpc'/'generate_vectors.py')
sym=load('mimo_lut',HERE.parent/'aerial-pusch-symbol'/'prepare.py')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def profile(rb,mcs,layers):
    assert 4<=rb<=273 and layers in (1,2,4)
    util=SDK/'pyaerial/src/aerial/phy5g/ldpc/util.py';tree=ast.parse(util.read_text());defs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in prof.NAMES]
    ns=dict(np=np,math=math,List=list,Tuple=tuple);exec(compile(ast.Module(body=defs,type_ignores=[]),str(util),'exec'),ns)
    q,rate=ns['get_mcs'](mcs,1);assert q in (2,4,6)
    a=ns['get_tb_size'](mod_order=q,code_rate=rate,dmrs_syms=[0,0,1]+[0]*11,num_prbs=rb,start_sym=2,num_symbols=12,num_layers=layers)
    bg=ns['get_base_graph'](a,rate/1024);z=ns['find_lifting_size'](bg,a);l=16 if a<=3824 else 24;b=a+l;c=math.ceil(b/(ns['max_code_block_size'](bg)-24)) if b>ns['max_code_block_size'](bg) else 1
    assert b%c==0, (b,c,rb,'nonintegral CB segmentation unsupported')
    d=b//c;kp=d+(24 if c>1 else 0);kb,m,n=(22,46,68) if bg==1 else (10,42,52);assert kp<=kb*z and kp>=2*z and a%8==0
    re_total=132*rb*layers
    return dict(RB=rb,MCS=mcs,QM=q,RATE10=int(rate*10),LAYERS=layers,FILTER_IN=4,BG=bg,F=12*rb,CARRIER=3276,NS=14,NR=2,NP=6*rb,A=a,B=b,TBCRC=l,CB=c,DATA=d,KP=kp,K=kb*z,Z=z,W=(z+31)//32,KB=kb,M=m,N=n,NNZ=316 if bg==1 else 197,G=q*re_total,RE=re_total)
def crc(bits,l,poly):
    r=0
    for b in bits:r=((r<<1)&((1<<l)-1))^(poly if ((r>>(l-1))^int(b))&1 else 0)
    return r
def append_crc(bits,l,poly):
    c=crc(bits,l,poly);out=np.r_[bits,np.array([(c>>(l-1-i))&1 for i in range(l)],np.uint8)];assert crc(out,l,poly)==0;return out

def main():
    out=Path(sys.argv[1]);rb,mcs,layers=map(int,sys.argv[2:5]);p=profile(rb,mcs,layers);q=p['QM']
    if len(sys.argv)==6:
        g=int(sys.argv[5]);assert 0<g<=p['G'] and g%(q*layers)==0;p['G']=g;p['RE']=g//q
    out.mkdir(parents=True,exist_ok=True);src,rows,cols,sh,edges=prof.graph(SDK,p,ref.ints)
    # Original modulation mapper amplitude table check for the data mapping.
    ms=SDK/'cuPHY/src/cuphy/modulation_mapper/modulation_mapper.cu';amp=qam(q)
    if q>2:
        table=np.array([float(x) for x in re.search(r'\brev_qam_'+str(1<<q)+r'\[\d+\]\s*=\s*\{(.*?)\}',ms.read_text(),re.S)[1].split(',') if x.strip()],np.float32);np.testing.assert_allclose(table,amp,rtol=1e-7,atol=1e-8)
    arr=''.join('constexpr float '+name+'['+str(len(amp))+']={'+','.join(f'{float(x):.10e}f' for x in amp)+'};\n' for name in ('AMP_RX','AMP_TX'))
    (out/'profile.h').write_text(prof.header(p,edges)+arr);np.array(rows+cols+sh,dtype='<u4').tofile(out/'table.bin')
    a,b,cb,kp,k,z,w,kb,n,g,re_total=[p[x] for x in ('A','B','CB','KP','K','Z','W','KB','N','G','RE')];nw=(g+31)//32
    lut=SDK/'build-pyaerial-x86/cuPHY/src/cuphy/LUTS';l1,l2=[lut/x for x in ('GOLD_1_SEQ_LUT.h','GOLD_2_32_P_LUT.h')];v1,v2=sym.load_lut(l1)[:nw],sym.load_lut(l2)[:nw];assert len(v1)==len(v2)==nw
    np.column_stack((v1,v2)).astype('<u4').tofile(out/'gold_lut.bin')
    def emit_reference(rnti,seed,suffix):
        payload=np.random.default_rng(seed).integers(0,256,a//8,dtype=np.uint8);tb=append_crc(np.unpackbits(payload,bitorder='big'),p['TBCRC'],0x1021 if p['TBCRC']==16 else 0x864cfb);cases=[]
        for x in np.split(tb,cb):
            code=append_crc(x,24,0x800063) if cb>1 else x;code=np.pad(code,(0,k-kp));cases.append([sum(int(x)<<i for i,x in enumerate(code[j*z:(j+1)*z])) for j in range(kb)])
        ref.Z,ref.W,ref.KB,ref.M,ref.N=z,w,kb,p['M'],n;code=ref.references(edges,cases);np.array(ref.words(code),dtype='<u4').tofile(out/('reference-code'+suffix+'.bin'));payload.tofile(out/('reference-payload'+suffix+'.bin'))
        selected=[];physical_re=re_total//layers;num_low=cb-physical_re%cb
        for bidx,c in enumerate(code):
            e=q*layers*(physical_re//cb+(bidx>=num_low));assert e%(q*layers)==0
            bits=np.array([(v>>t)&1 for v in c for t in range(z)],np.uint8);pos=np.arange(2*z,n*z);pos=pos[(pos<kp)|(pos>=k)];circ=bits[pos];selected.append(circ[np.arange(e)%len(circ)].reshape(q,e//q).T.reshape(-1))
        coded=np.concatenate(selected);assert len(coded)==g;coded.tofile(out/('reference-rm'+suffix+'.bin'));(coded^gold(rnti<<15,g)).tofile(out/('reference-scrambled'+suffix+'.bin'))
    emit_reference(1234,2026112603+layers,'');
    if layers==1:emit_reference(5678,2026112619,'-ue1')
    (out/'manifest.json').write_text(json.dumps(dict(profile=p,source_sha256={str(f):sha(f) for f in (src,ms,l1,l2,SDK/'pyaerial/src/aerial/phy5g/ldpc/util.py')},reference='direct GF(2) solve, independent 38.212 circular buffer mapping and direct Gold sequence; single codeword with L-layer grouping'),indent=2));print('MIMO_PROFILE',json.dumps(p),flush=True)
if __name__=='__main__':main()
