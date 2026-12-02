"""Native PUCCH Format 2 and short UCI decoders."""
import numpy as np
from backend import ASSETS,check,half
from polar import decode_segment


def f2_params(ns,nrb,slot,start_sym,start_rb,second_rb,dmrs_id,rnti,data_id):
    check(ns in (1,2) and 1<=nrb<=16 and 0<=start_sym<=14-ns and 0<=slot<320,'F2 allocation')
    starts=[start_rb, start_rb if second_rb is None else second_rb][:ns]
    check(all(0<=k<=273-nrb for k in starts) and 0<=dmrs_id<=65535 and 0<=rnti<=65535 and 0<=data_id<=1023,'F2 ids/RB')
    seeds=[(rnti*32768+data_id)&0x7fffffff]+[((1<<17)*(14*slot+start_sym+t+1)*(2*dmrs_id+1)+2*dmrs_id)&0x7fffffff for t in range(ns)]
    words=(max(ns*nrb*16,8*(max(starts)+nrb))+31)//32
    return starts,seeds,words

def f2_frontend(d,iq,*,slot,start_sym,start_rb,second_rb=None,dmrs_id,rnti,data_id,scs=30000,threshold_db=-10.):
    x=np.asarray(iq);check(x.ndim==3 and x.shape[2]%12==0 and 1<=x.shape[1]<=16 and np.iscomplexobj(x),'F2 IQ tensor');ns,nr,F=x.shape;nrb=F//12;N=F//3
    starts,seeds,words=f2_params(ns,nrb,slot,start_sym,start_rb,second_rb,dmrs_id,rnti,data_id);v=(ns,nr,nrb,words,*starts);w=np.fromfile(ASSETS/f'f2_W{min(nrb,4)}.bin','<c8');lut=np.fromfile(ASSETS/'gold_lut.bin','<u4');check(words<=len(lut)//2 and scs>0,'F2 Gold/Scs')
    with d.buffers() as alloc:
        rx=alloc(x.shape,np.complex64,half(x));se=alloc(len(seeds),np.uint32,seeds);off=alloc(len(seeds),np.uint32,np.zeros(len(seeds),np.uint32));lu=alloc(lut.shape,np.uint32,lut);gold=alloc((ns+1,words),np.uint32);p=alloc((ns,N),np.complex64);ls=alloc((ns,nr,N),np.complex64);h=alloc(x.shape,np.complex64);wt=alloc(w.shape,np.complex64,w);m=alloc(5,np.float32);llr=alloc(ns*nrb*16,np.float32)
        cy=[d.launch(15,[se,off,lu,gold],(ns+1,words),work=(ns+1)*words),d.launch(18,[rx,gold,p,ls],v,work=ns*nr*N),d.launch(19,[ls,wt,h],v,work=x.size),d.launch(20,[rx,p,h,ls,m],v,(scs,),work=1),d.launch(21,[rx,h,m,gold,llr],v,work=ns*nrb*8)]
        metrics=m.read().tolist();y=llr.read().copy();he=h.read().copy();le=ls.read().copy();pe=p.read().copy()
    sinr=10*np.log10(max(metrics[2],1e-10)/metrics[1]);return dict(llr=y,h=he,ls=le,pilots=pe,noise=metrics[0],noise_corrected=metrics[1],signal=metrics[2],rssi=metrics[3],ta_us=metrics[4],sinr_db=float(sinr),dtx=bool(sinr<threshold_db),cycles=cy)

def rm_decode(d,llr,K):
    x=np.asarray(llr);check(x.ndim==2 and 3<=K<=11 and K<=x.shape[1]<=8192 and np.isfinite(x).all(),'RM input');B,E=x.shape;C=1<<K;book=np.fromfile(ASSETS/'rm_codebook.bin','<u4')
    with d.buffers() as alloc:
        a=alloc(x.shape,np.float32,x);s=alloc((B,32),np.float32);c=alloc(C,np.uint32,book[:C]);m=alloc((B,C),np.float32);i=alloc(B,np.uint32);m0=alloc(B,np.float32);v=(B,E,K)
        cy=[d.launch(22,[a,s],v,work=B*32),d.launch(23,[s,c,m],v,work=B*C),d.launch(24,[m,i,m0],v,work=B)]
        idx=i.read().copy();score=m0.read().copy();metrics=m.read().copy()
    bits=((idx[:,None]>>np.arange(K))&1).astype(np.uint8);return bits,score,metrics,cy

def simplex_decode(d,llr,K,Qm=2):
    x=np.asarray(llr);check(x.ndim==2 and K in (1,2) and Qm in (1,2,4,6,8) and x.shape[1]>=K and x.shape[1]%Qm==0 and np.isfinite(x).all(),'simplex input');B,E=x.shape
    with d.buffers() as alloc:
        a=alloc(x.shape,np.float32,x);i=alloc(B,np.uint32);s=alloc(B,np.float32);cy=d.launch(25,[a,i,s],(B,E,K,Qm),work=B);idx=i.read().copy();score=s.read().copy()
    return ((idx[:,None]>>np.arange(K))&1).astype(np.uint8),score,[cy]

def decode_uci(d,llr,A,L=1,Qm=2):
    x=np.asarray(llr)[None,:] if np.asarray(llr).ndim==1 else np.asarray(llr)
    if A<=2:
        b,score,c=simplex_decode(d,x,A,Qm);return b,score,c
    if A<=11:
        b,score,_,c=rm_decode(d,x,A);return b,score,c
    return decode_segment(d,x,A,L)

def f2_receive(d,iq,A,L=1,**kwargs):
    r=f2_frontend(d,iq,**kwargs);b,s,cy=decode_uci(d,r['llr'],A,L);r.update(payload=b,status=s,decoder_cycles=cy);return r

def short_reference_encode(bits,E,Qm=2):
    x=np.asarray(bits);K=len(x);idx=sum(int(v)<<j for j,v in enumerate(x));check(1<=K<=11,'short UCI')
    if K==1:return np.full(E,x[0],np.uint8)
    if K==2:
        q=[x[0],x[1],x[0]^x[1]];r=[q[0],q[1],q[2],q[0],q[1],q[2]] if Qm==2 else q
        return np.resize(np.asarray(r,np.uint8),E)
    c=int(np.fromfile(ASSETS/'rm_codebook.bin','<u4')[idx]);return np.array([(c>>(31-i%32))&1 for i in range(E)],np.uint8)

def f3_config(ns,rb,slot,start,hop_id,rnti,data_id,additional=False,Qm=2):
    from geometry import gold_reference,largest_prime_below
    import json
    check(4<=ns<=14 and rb in (1,2,3,4,8,12,16) and 0<=start<=14-ns and 0<=slot<160 and 0<=hop_id<=1023 and Qm in (1,2),'F3 allocation; no hops, full W4 blocks only')
    check(not additional or ns>=10,'additional DMRS only for >=10 symbols');p=json.loads((ASSETS/'f3_patterns.json').read_text())[str(ns)+('_add' if additional else '')]
    g=gold_reference(hop_id,112*slot+8*(start+ns));off=112*slot+8*start;cs=np.array([sum(g[off+8*i+j]<<j for j in range(8))%12 for i in range(ns)],np.uint32)
    F=12*rb;u=hop_id%30;prime=largest_prime_below(F) if F>=36 else 0;q=(prime*(u+1)+15)//31
    E=len(p['data'])*F*Qm;seed=(rnti*32768+data_id)&0x7fffffff;check(0<=rnti<=65535 and 0<=data_id<=1023,'F3 scramble IDs')
    return p,cs,prime,q,u,E,seed

def f3_receive(d,iq,A,*,slot,start,hop_id,rnti,data_id,additional=False,Qm=2,L=1,scs=30000,energy_threshold=1e-8):
    x=np.asarray(iq);check(x.ndim==3 and 1<=x.shape[1]<=4 and x.shape[2]%12==0 and np.iscomplexobj(x),'F3 IQ');ns,nr,F=x.shape;rb=F//12
    p,cs,prime,q,u,E,seed=f3_config(ns,rb,slot,start,hop_id,rnti,data_id,additional,Qm);dm,da=p['dmrs'],p['data'];nd,na=len(dm),len(da);v=(ns,nr,F,nd,na,u,prime,q,Qm);words=(E+31)//32
    phi=np.fromfile(ASSETS/f'f3_phi{F}.bin',np.int8) if F<36 else np.zeros(1,np.int8);phase=np.fromfile(ASSETS/'pucch0_phase.bin','<c8');w=np.fromfile(ASSETS/f'f3_W{min(rb,4)}.bin','<c8');lut=np.fromfile(ASSETS/'gold_lut.bin','<u4');tw=np.exp(2j*np.pi*np.arange(F)/F).astype(np.complex64);check(words<=len(lut)//2,'F3 Gold')
    with d.buffers() as alloc:
        rx=alloc(x.shape,np.complex64,half(x));m=alloc(nd,np.uint32,dm);z=alloc(na,np.uint32,da);c=alloc(ns,np.uint32,cs);ph=alloc(phi.shape,np.int8,phi);phs=alloc(phase.shape,np.complex64,phase);pi=alloc((nd,F),np.complex64);ls=alloc((nd,nr,F),np.complex64);wt=alloc(w.shape,np.complex64,w);h=alloc(ls.host.shape,np.complex64);stats=alloc(4,np.float32)
        eq=alloc((na,F),np.complex64);out=alloc((na,F),np.complex64);twb=alloc(F,np.complex64,tw);se=alloc(1,np.uint32,[seed]);off=alloc(1,np.uint32,[0]);lu=alloc(lut.shape,np.uint32,lut);gold=alloc(words,np.uint32);llr=alloc(E,np.float32)
        cy=[d.launch(26,[rx,m,c,ph,phs,pi,ls],v,work=nd*F),d.launch(27,[ls,wt,h],v,work=nd*nr*F),d.launch(28,[rx,m,pi,h,stats],v,(scs,),work=1),d.launch(29,[rx,z,h,stats,eq],v,work=na*F),d.launch(30,[eq,twb,out],v,work=na*F),d.launch(15,[se,off,lu,gold],(1,words),work=words),d.launch(31,[out,gold,stats,llr],v,work=E)]
        y=llr.read().copy();ms=stats.read().tolist();pil=pi.read().copy();he=h.read().copy();ee=eq.read().copy();idft=out.read().copy()
    b,s,decy=decode_uci(d,y,A,L,Qm);return dict(payload=b,status=s,cycles=cy,decoder_cycles=decy,llr=y,pilots=pil,h=he,eq=ee,idft=idft,noise=ms[0],signal=ms[1],ta_us=ms[3],dtx=bool(ms[1]<energy_threshold))
