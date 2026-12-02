"""Generate the compile-time geometry from Aerial's actual TBS/LDPC utilities.

Profiles retain the notebook's single-layer, 2-RX, 12-symbol, CDM2
geometry. Both upstream WFreq4 and WFreq interpolation paths are admitted.
The encoder derives the four-parity cyclic elimination plan from each actual
BG/Z table; the independent reference solves the full GF(2) equations instead.
"""
import ast
import math
import re
import numpy as np

NAMES={'get_mcs','get_tb_size','get_base_graph','max_code_block_size',
       'get_num_info_nodes','find_lifting_size','get_code_block_num_info_bits',
       'get_num_code_blocks','get_crc_len','add_crc_len'}

def from_sdk(sdk,rb,mcs):
    assert 4<=rb<=273, 'requires 4..273 RB; WFreqSmall not yet implemented'
    assert 0<=mcs<=28, 'MCS table0 only'
    p=sdk/'pyaerial/src/aerial/phy5g/ldpc/util.py'
    tree=ast.parse(p.read_text());defs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in NAMES]
    ns=dict(np=np,math=math,List=list,Tuple=tuple);exec(compile(ast.Module(body=defs,type_ignores=[]),str(p),'exec'),ns)
    qm,rate=ns['get_mcs'](mcs,1);assert qm in (2,4,6)
    a=ns['get_tb_size'](mod_order=qm,code_rate=rate,dmrs_syms=[0,0,1]+[0]*11,num_prbs=rb,start_sym=2,num_symbols=12,num_layers=1)
    bg=ns['get_base_graph'](a,rate/1024);z=ns['find_lifting_size'](bg,a);l=16 if a<=3824 else 24;b=a+l
    c=math.ceil(b/(ns['max_code_block_size'](bg)-24)) if b>ns['max_code_block_size'](bg) else 1
    assert b%c==0, 'nonintegral CB segmentation unsupported by this profile'
    d=b//c;kp=d+(24 if c>1 else 0);kb,m,n=(22,46,68) if bg==1 else (10,42,52)
    assert kp<=kb*z and kp>=2*z and a%8==0
    fi=8 if rb>=8 and rb%4==0 else 4
    return dict(RB=rb,MCS=mcs,QM=qm,RATE10=int(rate*10),FILTER_IN=fi,BG=bg,F=12*rb,CARRIER=3276,NS=14,NR=2,NP=6*rb,A=a,B=b,TBCRC=l,CB=c,DATA=d,KP=kp,K=kb*z,Z=z,W=(z+31)//32,KB=kb,M=m,N=n,NNZ=316 if bg==1 else 197,G=qm*132*rb,RE=132*rb)

def graph(sdk,p,ints):
    src=sdk/'cuPHY/src/cuphy/error_correction/nrLDPC.cuh';t=src.read_text();bg,z=p['BG'],p['Z']
    def arr(name):return ints(re.search(r'\b'+name+r'\[[^\]]+\]\s*=\s*\{(.*?)\};',t,re.S)[1])
    rows=arr(f'bg{bg}_csr_row_array');cols=arr(f'bg{bg}_csr_col_array');sec=t[t.index(f'bg{bg}_shift_Z[NUM_Z_TABLES]'):]
    sh=ints(re.search(r'\{\s*/\*\s*iLS = \d+, Z = '+str(z)+r'\s*\*/(.*?)\}',sec,re.S)[1]);assert len(rows)==p['M']+1 and rows[-1]==len(cols)==len(sh)==p['NNZ']
    edges=[list(zip(cols[rows[r]:rows[r+1]],sh[rows[r]:rows[r+1]])) for r in range(p['M'])]
    assert all(len({c for c,s in e})==len(e) and all(0<=s<z for c,s in e) for e in edges)
    return src,rows,cols,sh,edges

def parity_plan(edges,p):
    kb,z=p['KB'],p['Z'];odd=set()
    for e in edges[:4]:
        for c,s in e:
            if c>=kb:odd.symmetric_difference_update({(c,s)})
    assert len(odd)==1
    col,s=odd.pop();assert col==kb
    known={kb};plan=[]
    while len(known)<4:
        for r,e in enumerate(edges[:4]):
            rem=[(c,s) for c,s in e if c>=kb and c not in known]
            if len(rem)==1:
                c,s0=rem[0];plan.append((r,c-kb,(-s0)%z));known.add(c);break
        else:raise ValueError('non-triangular first parity block')
    assert all((kb+r,0) in edges[r] and all(c<kb+4 or c==kb+r for c,_ in edges[r]) for r in range(4,p['M']))
    return (-s)%z,plan

def header(p,edges):
    s,plan=parity_plan(edges,p)
    z,kb=p['Z'],p['KB'];expr={0:{(r,s) for r in range(4)}}
    for r,c,shift in plan:
        terms={(r,shift)}
        for col,rot in edges[r]:
            if col>=kb and col-kb!=c:terms.symmetric_difference_update({(rr,(ss+rot+shift)%z) for rr,ss in expr[col-kb]})
        expr[c]=terms
    count=[len(expr[i]) for i in range(4)];width=max(count)
    pairs=[sorted(expr[i])+[(0,0)]*(width-count[i]) for i in range(4)]
    return '#pragma once\n'+''.join(f'constexpr unsigned {k}={v};\n' for k,v in p.items())+f'constexpr unsigned P_WIDTH={width};\n'+f'constexpr unsigned P_COUNT[4]={{{",".join(map(str,count))}}};\n'+''.join('constexpr unsigned '+name+'[4][P_WIDTH]={' + ','.join('{'+','.join(str(x[j]) for x in e)+'}' for e in pairs)+'};\n' for j,name in enumerate(('P_ROWS','P_SHIFTS')))
