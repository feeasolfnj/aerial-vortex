"""Native one-DCI PDCCH and one-SSB transmit pipelines; no precoding."""
import numpy as np
from backend import ASSETS,check
from polar import polar_config,table


def dl_params(A,E):
    check(12<=A<=140 and E>=A+24,'DL polar payload length')
    c=polar_config(A,E,False,width=24,nmax=9);j=np.flatnonzero(c.types==1);inter=[x-(164-c.K) for x in table()['dl_interleave'] if x>=164-c.K]
    place=np.full(c.N,0xffffffff,np.uint32);place[j]=inter;return c,place

def dl_encode(d,payload,E,crc_rnti=0,dci=True):
    payload=np.asarray(payload);check(payload.ndim==1 and np.all((payload==0)|(payload==1)) and 0<=crc_rnti<=65535,'DL bits or RNTI')
    A=len(payload);c,place=dl_params(A,E);v=(1,c.N,A,E,1,int(dci),crc_rnti)
    with d.buffers() as alloc:
        x=alloc(A,np.uint8,payload);p=alloc(c.N,np.uint32,place);code=alloc(c.N,np.uint8);m=alloc(E,np.uint32,c.mapping);out=alloc(E,np.uint8)
        cy=[d.launch(14,[x,p,code],v,blocks=1,lmem=c.N),d.launch(8,[code,m,out],v,work=E)]
        return code.read().copy(),out.read().copy(),cy


def modulate_grid(d,tx,grid,entries,seeds,offset,words,beta,pilot_beta,ssb=None):
    x=np.asarray(grid);check(x.ndim==2 and x.shape[0]==14 and np.iscomplexobj(x),'grid must be [14,subcarriers]')
    e=np.asarray(entries,np.uint32);seed=np.asarray(seeds,np.uint32);off=np.asarray(offset,np.uint32);check(len(seed)==len(off)>0 and e.shape==(len(e),4),'map shape')
    check(len(set(map(int,e[:,0])))==len(e) and np.max(e[:,0])<x.size and np.max(e[:,1])<len(seed) and np.max(e[:,2])+1<32*words and (e[:,2]%2==0).all(),'map bounds')
    lut=np.fromfile(ASSETS/'gold_lut.bin','<u4');check(max(off)+words<=len(lut)//2 and np.all(seed<2**31),'Gold dimensions')
    with d.buffers() as alloc:
        g=alloc(x.shape,np.complex64,x);m=alloc(e.shape,np.uint32,e);s=alloc(seed.shape,np.uint32,seed);o=alloc(off.shape,np.uint32,off);l=alloc(lut.shape,np.uint32,lut);gold=alloc((len(seed),words),np.uint32);t=alloc(len(tx),np.uint8,tx)
        cy=[d.launch(15,[s,o,l,gold],(len(seed),words),work=len(seed)*words),d.launch(16,[m,gold,t,g],(len(e),words),(beta,pilot_beta),work=len(e))]
        if ssb is not None:
            nid,f0,t0,bpss,bsss=ssb;seq=np.fromfile(ASSETS/'ss_sequences.bin',np.uint8);p=alloc(seq.shape,np.uint8,seq);cy.append(d.launch(17,[p,g],(x.shape[1],nid,f0,t0),(bpss,bsss),work=127))
        return g.read().copy(),gold.read().copy(),cy


def pdcch_plan(nrb,groups,start_rb,start_sym,n_sym,level,cce,bundle_size=6,interleaver_size=0,shift=0,coreset_type=1):
    check(1<=nrb<=273 and n_sym in (1,2,3) and 0<=start_sym<=14-n_sym and level in (1,2,4,8,16),'PDCCH geometry')
    check(len(groups)>0 and sorted(set(groups))==list(groups) and 0<=start_rb and 0<=groups[0] and start_rb+6*(groups[-1]+1)<=nrb,'CORESET frequency map')
    nc=len(groups)*n_sym;check(0<=cce<=nc-level and cce%level==0,'CCE location')
    check(bundle_size in (2,3,6) and bundle_size%n_sym==0 and 6%bundle_size==0,'REG bundle size')
    if not interleaver_size:check(bundle_size==6,'noninterleaved uses 6-REG bundle')
    bpl=6//bundle_size;nb=bpl*nc;pergroup=bpl*n_sym;crb=bundle_size//n_sym
    if interleaver_size:check(interleaver_size in (2,3,6) and nb%interleaver_size==0,'REG interleaver')
    bundles=[]
    for k in range(bpl*cce,bpl*(cce+level)):
        if interleaver_size:k=(k%interleaver_size*(nb//interleaver_size)+k//interleaver_size+shift)%nb
        bundles.append(groups[k//pergroup]*pergroup+k%pergroup)
    bundles.sort();entries=[];bit=0
    check(coreset_type in (0,1),'CORESET type')
    for sym in range(n_sym):
        for b in bundles:
            for r in range(crb):
                rb=b*crb+r
                for tone in range(12):
                    out=(start_sym+sym)*12*nrb+12*(start_rb+rb)+tone
                    if tone%4==1:entries.append((out,sym+1,(start_rb*6 if coreset_type else 0)+rb*6+2*(tone//4),0xffffffff))
                    else:entries.append((out,0,bit,bit));bit+=2
    assert bit==108*level and len(entries)==72*level
    return entries

def pdcch(d,payload,grid,*,groups,start_rb,start_sym,n_sym,level,cce,slot,dmrs_id,crc_rnti,data_rnti,bundle_size=6,interleaver_size=0,shift=0,coreset_type=1,beta=1.,dmrs_beta=1.):
    nrb=grid.shape[1]//12;check(grid.shape[1]==12*nrb and 0<=slot<320 and 0<=dmrs_id<=65535 and 0<=data_rnti<=65535,'PDCCH static')
    e=pdcch_plan(nrb,groups,start_rb,start_sym,n_sym,level,cce,bundle_size,interleaver_size,shift,coreset_type);code,tx,cy=dl_encode(d,payload,108*level,crc_rnti,True)
    seeds=[((data_rnti<<16)+dmrs_id)&0x7fffffff]+[((1<<17)*(14*slot+start_sym+t+1)*(2*dmrs_id+1)+2*dmrs_id)&0x7fffffff for t in range(n_sym)]
    words=(max(m[2] for m in e)+2+31)//32;out,g,c2=modulate_grid(d,tx,grid,e,seeds,[0]*len(seeds),words,beta,dmrs_beta)
    return dict(grid=out,code=code,tx=tx,cycles=cy+c2,entries=e,seeds=seeds)

PBCH_MAP=[28,0,31,30,7,29,25,27,5,8,24,9,10,11,12,13,1,4,3,14,15,16,17,2,26,18,19,20,21,22,6,23]

def pbch_payload(mib,sfn,nhf,block,lmax,kssb,nid):
    # Aerial's original SsbTx::preparePBCH host-side payload assembly.
    from geometry import gold_reference
    check(0<=mib<2**24 and 0<=sfn<1024 and nhf in (0,1) and lmax in (4,8,64) and 0<=block<lmax and 0<=kssb<=31 and 0<=nid<1008,'SSB config')
    a03=sfn&15;last=(block>>3) if lmax==64 else ((kssb>>4)<<2);abar=(mib<<8)|(a03<<4)|(nhf<<3)|last
    mask=0x01000041|(0x1c if lmax==64 else 0);M=26 if lmax==64 else 29;v=(a03&6)>>1;c=gold_reference(nid,v*M+32);j=0;out=[]
    for i,k in enumerate(PBCH_MAP):
        b=(abar>>(31-k))&1
        if not (mask>>i)&1:b^=c[v*M+j];j+=1
        out.append(b)
    assert j==M;return np.array(out,np.uint8)

def ssb_plan(nsc,f0,t0,nid):
    check(f0>=0 and f0+240<=nsc and 0<=t0<=10,'SSB position');e=[];data=pilot=0;v=nid%4
    for sym,tones in ((1,range(240)),(2,list(range(48))+list(range(192,240))),(3,range(240))):
        for k in tones:
            pos=(t0+sym)*nsc+f0+k
            if k%4==v:e.append((pos,1,2*pilot,0xffffffff));pilot+=1
            else:e.append((pos,0,2*data,2*data));data+=1
    assert data==432 and pilot==144;return e

def ssb(d,mib,grid,*,sfn,nhf,block,lmax,kssb,nid,f0,t0,beta_pss=1.,beta_sss=1.):
    p=pbch_payload(mib,sfn,nhf,block,lmax,kssb,nid);code,tx,cy=dl_encode(d,p,864,0,False);e=ssb_plan(grid.shape[1],f0,t0,nid)
    v=block&(3 if lmax==4 else 7);issb=v+(4*nhf if lmax==4 else 0);init=(1<<11)*(issb+1)*((nid>>2)+1)+(1<<6)*(issb+1)+(nid&3)
    out,g,c2=modulate_grid(d,tx,grid,e,[nid,init],[27*v,0],27,beta_sss,beta_sss,(nid,f0,t0,beta_pss,beta_sss))
    return dict(grid=out,code=code,tx=tx,cycles=cy+c2,entries=e,seeds=[nid,init],offset=[27*v,0],payload=p)
