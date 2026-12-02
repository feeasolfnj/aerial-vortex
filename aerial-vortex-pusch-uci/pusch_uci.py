#!/usr/bin/env python3
"""Native Vortex UL-SCH + HARQ-ACK + CSI 1/2 closed-loop test.

All data transformation stages share one device. The host plans RE allocation
and supplies configuration/fixtures; it never supplies true channel to RX.
"""
import argparse,importlib.util,json,os,sys,time,math
from pathlib import Path
from contextlib import ExitStack
import numpy as np
from plan import CASES,FIELDS,CSI2_TABLE,STREAMS,ERASURE,from_profile,lengths,make_plan,csi2_index,ALPHA,CSI_BETA,frac
from polar import segment_config,encode_reference
from backend import ASSETS as CONTROL_ASSETS

HERE=Path(__file__).resolve().parent;ROOT=Path(os.environ.get('VORTEX_UCI_ROOT',str(Path.home() / 'vortex-pusch-uci-20261127')))
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
mb=load('uci_mimo_backend',HERE.parent/'aerial-vortex-mimo'/'backend.py')

def gold_reference(seed,n):
    x=np.zeros(1600+n+31,np.uint8);y=np.zeros_like(x);x[0]=1;y[:31]=[(seed>>j)&1 for j in range(31)]
    for i in range(1600+n):x[i+31]=x[i+3]^x[i];y[i+31]=y[i+3]^y[i+2]^y[i+1]^y[i]
    return x[1600:1600+n]^y[1600:1600+n]
def pilot_seq(f):
    v=1-2*gold_reference(((1<<17)*3*(2*41+1)+2*41)&0x7fffffff,f).reshape(-1,2).astype(np.float32)
    return ((v[:,0]+1j*v[:,1])/np.sqrt(2)).astype(np.complex64)
def fixture(g,seed):
    rng=np.random.default_rng(seed);r=max(2,2*g.layers);l=g.layers;f=g.F;d=len(g.data)
    def mat(shape):return (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2)
    a,_=np.linalg.qr(mat((r,l)));h0=a@(np.eye(l)+.15*mat((l,l))/np.sqrt(l));h=np.repeat(h0[None],f,axis=0);h+=.06*mat((r,l))[None]/np.sqrt(r)*np.exp(-2j*np.pi*np.arange(f)[:,None,None]/2048)
    delta=np.arange(r)[:,None]-np.arange(r)[None,:];cov=10**(-3.5)*(.2**np.abs(delta))*np.exp(1j*.3*delta)
    noise=(mat((d+1,f,r))@np.linalg.cholesky(cov).T).astype(np.complex64)
    return r,h.astype(np.complex64),noise,pilot_seq(f)

def short_ref(bits,E,Q,book):
    A=len(bits)
    if A==1:
        pattern=np.full(Q,-1,np.int8);pattern[:2]=[bits[0],-2]
    elif A==2:
        pattern=np.full((3,Q),-1,np.int8);a,b=bits;pattern[:,:2]=[[a,b],[a^b,a],[b,a^b]];pattern=pattern.ravel()
    else:
        k=sum(int(x)<<i for i,x in enumerate(bits));word=int(book[k]);pattern=np.array([(word>>(31-i))&1 for i in range(32)],np.int8)
    return np.resize(pattern,E)

def seg_payload(bits,c,nc):
    if nc==1:return bits.reshape(1,-1)
    # 38.212 odd A adds a filler zero to the first polar segment.
    return np.stack([np.pad(bits[:len(bits)//2],(len(bits)%2,0)),bits[len(bits)//2:]])

class Session:
    def __init__(self,dev,stack):self.dev=dev;self.s=stack;self.book=np.fromfile(CONTROL_ASSETS/'rm_codebook.bin','<u4');self.bb=self.buf(self.book)
    def buf(self,a):return self.s.enter_context(mb.Buf(self.dev,a))
    def z(self,shape,t):return self.buf(np.zeros(shape,t))
    def encode_uci(self,bits,E,Q):
        A=len(bits)
        if not A:assert E==0;return self.z(1,np.int8),{},np.empty(0,np.int8)
        assert E>0 and E%Q==0
        if A<=11:
            x=self.buf(bits);out=self.z(E,np.int8);cy={'short_encode':self.dev.launch(17,[x,self.bb,out],[E,A,Q],work=E)};ref=short_ref(bits,E,Q,self.book)
        else:
            c,nc=segment_config(A,E);x0=seg_payload(bits,c,nc);x=self.buf(x0);t=self.buf(c.types);o=self.z((nc,c.N),np.uint8);mp=self.buf(c.mapping);out=self.z(E,np.int8);v=[nc,c.N,c.A,c.E,1,c.width,c.poly]
            cy={'polar_encode':self.dev.launch(20,[x,t,o],v,blocks=nc,lmem=c.N),'polar_rate_match':self.dev.launch(21,[o,mp,out],v,work=E)}
            refs=[encode_reference(c,a) for a in x0];np.testing.assert_array_equal(o.read(),np.stack([z[0] for z in refs]));ref=np.concatenate([z[1] for z in refs]).astype(np.int8)
        np.testing.assert_array_equal(out.read(),ref);return out,cy,ref
    def decode_uci(self,raw,A,E,Q,expected=None,list_size=2):
        assert A and E;cy={}
        if A<=11:
            ix=self.z(1,np.uint32);score=self.z(1,np.float32);out=self.z(A,np.uint8);v=[1,E,A,Q]
            if A<=2:cy['simplex_decode']=self.dev.launch(27,[raw,ix,score],v,work=1)
            else:
                rr=self.z(32,np.float32);met=self.z(1<<A,np.float32)
                cy['RM_rate_recovery']=self.dev.launch(24,[raw,rr],v,work=32);cy['RM_correlation']=self.dev.launch(25,[rr,self.bb,met],v,work=1<<A);cy['RM_decision']=self.dev.launch(26,[met,ix,score],v,work=1)
            cy['unpack_bits']=self.dev.launch(30,[ix,out],[A,0],work=A);stat=score.read().tolist();valid=stat[0]>0
        else:
            c,nc=segment_config(A,E);L=list_size;v=[nc,c.N,c.A,c.E,L,c.width,c.poly];groups=[[] for _ in range(c.N)]
            for i,k in enumerate(c.mapping):groups[k].append(i)
            off=self.buf(np.cumsum([0]+list(map(len,groups)),dtype=np.uint32));idx=self.buf(np.array([i for a in groups for i in a],np.uint32));ini=self.buf(c.initial);ch=self.z((nc,c.N),np.float32)
            cy['polar_rate_recovery']=self.dev.launch(22,[raw,off,idx,ini,ch],v,work=nc*c.N)
            ts=self.buf(c.types);alpha=self.z((nc,2*L,2*c.N),np.float32);beta=self.z((nc,2*L,2*c.N),np.uint8);u=self.z((nc,2*L,c.N),np.uint8);seg=self.z((nc,c.A),np.uint8);status=self.z((nc,3),np.float32)
            cy['polar_decode']=self.dev.launch(23,[ch,ts,alpha,beta,u,seg,status],v,work=nc);stat=status.read();valid=bool(np.all(stat[:,0]==1));stat=stat.tolist()
            if nc==1:out=seg
            else:out=self.z(A,np.uint8);cy['polar_CB_join']=self.dev.launch(30,[seg,out],[A,1,c.A],work=A)
        got=out.read().reshape(-1)
        if expected is not None:assert valid,stat;np.testing.assert_array_equal(got,expected)
        return out,dict(bits=got.tolist(),status=stat,valid=bool(valid),cycles=cy)
    def demux(self,raw,gold,indices,A,Q,gold_ref=None,raw_ref=None):
        E=len(indices);assert E>0;mp=self.buf(indices);out=self.z(E,np.float32);cy=self.dev.launch(19,[raw,mp,gold,out],[E,A,Q],work=E)
        if raw_ref is not None:
            assert gold_ref is not None;good=indices!=ERASURE;ref=np.zeros(E,np.float32);j=np.arange(E);active=good.copy()
            if 0<A<=2:active&=j%Q<2
            phys=indices[active].astype(np.int64);sign_idx=phys-((j[active]%Q==1)&(A==1));ref[active]=raw_ref[phys]*(1-2*gold_ref[sign_idx].astype(np.float32));np.testing.assert_array_equal(out.read(),ref)
        return out,cy

def txref(plan,streams,seq):
    tok=np.zeros(len(seq),np.int8)
    for k in STREAMS:
        ii=np.flatnonzero((plan['tx']>>28)==STREAMS.index(k));tok[ii]=streams[k][plan['tx'][ii]&0x0fffffff]
    out=np.zeros(len(seq),np.uint8)
    for i,v in enumerate(tok):out[i]=1 if v==-1 else out[i-1] if v==-2 else int(v)^int(seq[i])
    return tok,out

def data_decode(dev,c,p,raw,G):
    cb,n,z=p['CB'],p['N'],p['Z'];v=mb.CODEV.copy();v[8]=G;assert G>0 and G%(p['LAYERS']*p['QM'])==0
    result={'rate_recovery':dev.launch(14,[raw,c['app'],c['soft']],v,code=True,work=cb*n*z),'LDPC_decode':dev.launch(15,[c['app'],c['msg'],c['tab'],c['hard'],c['stat']],v,code=True,blocks=cb,lmem=dev.nt*4),'TB_CB_CRC':dev.launch(16,[c['hard'],c['output'],c['crc'],c['crc_table']],v,code=True,blocks=1,lmem=cb*4)}
    return result

def receive_uci(io,raw,gold,g,kw,metadata,*,fields=FIELDS,csi2_table=CSI2_TABLE,expected=None,raw_ref=None,gold_ref=None):
    """Receive-only device API: split a PUSCH LLR buffer, decode UCI and
    return the already-descrambled SCH LLR buffer for native LDPC decoding.

    `metadata` contains configured ACK/CSI1 lengths and optionally a static
    CSI2 length, or `dynamic=True` with the CSI1 field-to-size table. No
    transmitted bits or true channel are inputs. The optional references
    are solely assertions for the synthetic regression test.
    """
    dev=io.dev;b,z=io.buf,io.z;Q=g.qm;ack=int(metadata['ack']);csi1=int(metadata['csi1']);dynamic=bool(metadata.get('dynamic'));A2=0 if dynamic else int(metadata.get('csi2',0));cycles={};out={};decoded={};derived=None
    if dynamic:
        assert kw['data_present'] and csi1>0,'dynamic CSI2 currently supported with UL-SCH'
        assert fields and all(o>=0 and n>0 and o+n<=csi1 for o,n in fields)
        assert sum(n for _,n in fields)<=16 and len(csi2_table)==1<<sum(n for _,n in fields) and all(0<=a<=1706 for a in csi2_table)
    lens=lengths(g,ack,csi1,A2,**kw);plan=make_plan(g,ack,lens)
    for key,A in (('ack',ack),('csi1',csi1)):
        if not A:continue
        ll,cy=io.demux(raw,gold,plan['rx'][key],A,Q,gold_ref,raw_ref);cycles[key+'_demux']=cy;decoded[key],out[key]=io.decode_uci(ll,A,lens[key],Q,None if expected is None else expected[key])
    if dynamic:
        if not out['csi1']['valid']:raise RuntimeError('CSI1 decode failed; CSI2 size cannot be determined')
        offs=b(np.array([v[0] for v in fields],np.uint32));sizes=b(np.array([v[1] for v in fields],np.uint32));table=b(np.asarray(csi2_table,np.uint32));res=z(4,np.uint32)
        qa=lens['ack']//g.unit if ack>2 else 0;q1=lens['csi1']//g.unit;cap=math.ceil(frac(ALPHA[kw['alpha']])*g.nre);beta8=int(frac(CSI_BETA[kw['beta_csi2']])*8)
        cycles['CSI2_control']=dev.launch(29,[decoded['csi1'],offs,sizes,table,res],[len(fields),len(csi2_table),g.nre,kw['ksum'],g.unit,qa,q1,cap,beta8,int(kw['data_present'])],work=1)
        A2,idx,G2,Gsch=map(int,res.read());assert idx<len(csi2_table) and idx==csi2_index(decoded['csi1'].read().reshape(-1),fields) and csi2_table[idx]==A2
        lens=lengths(g,ack,csi1,A2,**kw);assert (G2,Gsch)==(lens['csi2'],lens['sch']);plan=make_plan(g,ack,lens);derived=dict(index=idx,A2=A2,rate_match_bits=G2,sch_bits=Gsch,allocation_on_device=True)
    if A2:
        ll,cy=io.demux(raw,gold,plan['rx']['csi2'],A2,Q,gold_ref,raw_ref);cycles['csi2_demux']=cy;_,out['csi2']=io.decode_uci(ll,A2,lens['csi2'],Q,None if expected is None else expected['csi2'])
    sch=None
    if lens['sch']:sch,cycles['ULSCH_demux']=io.demux(raw,gold,plan['rx']['sch'],0,Q,gold_ref,raw_ref)
    return dict(uci=out,plan=plan,sch_llr=sch,CSI2_derived=derived,cycles=cycles)

def run_case(name,driver,receiver_only_check=False):
    start=time.monotonic();path=ROOT/name;info=json.loads((path/'case.json').read_text());p=json.loads((path/'manifest.json').read_text())['profile'];s=info['spec'];g,kw,lens=from_profile(info['base_profile'],s)
    assert lens==info['lengths'];tx_plan=make_plan(g,s['ack'],lens);F,R,L,Q=g.F,max(2,2*g.layers),g.layers,g.qm;D=len(g.data);r,h,noise,pilot=fixture(g,20261127);assert r==R
    bit_payload={k:np.array(v,np.uint8) for k,v in info['uci_payloads'].items()};payload=np.fromfile(path/'reference-payload.bin',np.uint8);truth=np.fromfile(path/'reference-rm.bin',np.uint8) if s['data_present'] else np.empty(0,np.uint8)
    seq0=gold_reference(1234<<15,g.total);cycles={};streams={};uci_results={}
    with mb.Device(path,stage_count=31) as dev,ExitStack() as stack:
        io=Session(dev,stack);b,z=io.buf,io.z;data=None
        if s['data_present']:
            assert p['G']==lens['sch'];data=mb.coding_buffers(dev,stack,p,path,payload);params=mb.CODEV.copy();params[8]=lens['sch'];cycles['ULSCH_encode']=mb.encode(dev,data,p,params);cycles['ULSCH_encode']['rate_match']=cycles['ULSCH_encode'].pop('rate_match_scramble');np.testing.assert_array_equal(data['code'].read(),np.fromfile(path/'reference-code.bin','<u4'));np.testing.assert_array_equal(mb.unpack(data['bits'].read(),p['G']),truth);sch=data['bits']
        else:sch=z(1,np.uint32)
        streams['sch']=truth
        uci_buf={}
        for key in ('ack','csi1','csi2'):
            enc,cy,ref=io.encode_uci(bit_payload[key],lens[key],Q);cycles[key+'_encode']=cy;streams[key]=ref;uci_buf[key]=enc
        nwords=(g.total+31)//32;se=b(np.array([1234<<15],np.uint32));off=b(np.array([0],np.uint32));lut=b(np.fromfile(path/'gold_full.bin','<u4'));gold=z(nwords,np.uint32)
        cycles['shared_Gold']=dev.launch(28,[se,off,lut,gold],[1,nwords],work=nwords);np.testing.assert_array_equal(mb.unpack(gold.read(),g.total),seq0)
        mp=b(tx_plan['tx']);out=z(nwords,np.uint32);tokens=z(g.total,np.int8);cycles['mux_scramble']=dev.launch(18,[mp,sch,uci_buf['ack'],uci_buf['csi1'],uci_buf['csi2'],gold,out,tokens],[g.total],work=nwords)
        ref_tokens,ref_bits=txref(tx_plan,streams,seq0);np.testing.assert_array_equal(tokens.read(),ref_tokens);np.testing.assert_array_equal(mb.unpack(out.read(),g.total),ref_bits)
        # Existing native radio pipeline consumes the complete multiplexed
        # codeword rather than the shorter UL-SCH rate-matched sequence.
        seq,amps=b(pilot),b(mb.qam(Q));tr,awgn=b(h),b(noise);obs=z((1,R),np.complex64);tx=z((D+1,F,L),np.complex64);rx=z((D+1,F,R),np.complex64);V=[F,L,R,D,Q,0,0];beta=np.sqrt(2.)
        cycles['layer_mapping']=dev.launch(0,[out,seq,amps,tx],V,[0.,0.,beta],work=(D+1)*F*L);cycles['test_channel']=dev.launch(1,[tx,tr,awgn,rx],V,work=(D+1)*F*R)
        buf,rxc=mb._receive(dev,stack,rx,seq,amps,obs,F,R,L,D,Q,0,False,.02,1e-5,'wfreq',beta);cycles['radio_receive']=rxc;raw=buf['llr'];raw_ref=raw.read().reshape(-1);assert np.isfinite(raw_ref).all();hard=int(np.count_nonzero((raw_ref<0)!=ref_bits))
        # Receiver initially knows ACK and CSI1, not the decoded CSI2 size.
        cfg=dict(ack=s['ack'],csi1=s['csi1'],dynamic=bool(s.get('dynamic')))
        if not cfg['dynamic']:cfg['csi2']=s['csi2']
        received=receive_uci(io,raw,gold,g,kw,cfg,expected=bit_payload,raw_ref=raw_ref,gold_ref=seq0);rx_plan=received['plan'];derived=received['CSI2_derived'];uci_results=received['uci'];cycles.update(received['cycles']);assert rx_plan['lengths']==lens
        for k in STREAMS:np.testing.assert_array_equal(rx_plan['rx'][k],tx_plan['rx'][k])
        if receiver_only_check:
            independently_received=receive_uci(io,raw,gold,g,kw,cfg)
            assert independently_received['plan']['lengths']==rx_plan['lengths'] and independently_received['CSI2_derived']==derived
            for k,u in uci_results.items():assert independently_received['uci'][k]['bits']==u['bits'] and independently_received['uci'][k]['valid']==u['valid']
            if received['sch_llr'] is not None:np.testing.assert_array_equal(independently_received['sch_llr'].read(),received['sch_llr'].read())
        tb=None
        if s['data_present']:
            ll=received['sch_llr'];hard_data=(ll.read()<0);uncertain=rx_plan['rx']['sch']!=ERASURE;assert np.array_equal(hard_data[uncertain],truth[uncertain]),'nonpunctured UL-SCH hard error';cycles['ULSCH_decode']=data_decode(dev,data,p,ll,rx_plan['lengths']['sch']);crc=int(data['crc'].read()[0]);recovered=data['output'].read();np.testing.assert_array_equal(recovered,payload);assert crc==0;stats=data['stat'].read();assert np.all(stats[1::2]==0);tb=dict(bytes=len(payload),crc=crc,payload_errors=0,CB=p['CB'],Z=p['Z'],BG=p['BG'],iterations=stats[::2].tolist())
        maps=Path('/proc/self/maps').read_text();assert 'libvortex' in maps and 'libcuda.so' not in maps and 'libcudart.so' not in maps
        geom=dict(cores=dev.cores,warps=dev.warps,threads=dev.threads);nmse=float(np.sum(np.abs(buf['est'].read()-h)**2)/np.sum(np.abs(h)**2))
    # Known placeholders are not decoded information. Record their count and
    # actual hard decision errors without conflating them with puncture erasures.
    result=dict(name=name,driver=driver,geometry=geom,rb=g.rb,layers=L,rx_antennas=R,qm=Q,lengths=lens,uci_bits={k:len(v) for k,v in bit_payload.items()},uci=uci_results,punctured=tx_plan['erased'],placeholder_x=int((ref_tokens==-1).sum()),placeholder_y=int((ref_tokens==-2).sum()),raw_hard_errors=hard,channel_nmse=nmse,TB=tb,CSI2_derived=derived,cycles=cycles,exact_TX=True,exact_demux=True,receiver_only_verified=receiver_only_check,no_cuda=True,wall_seconds=time.monotonic()-start)
    target=ROOT/f'uci-{driver}-{name}.json';target.write_text(json.dumps(result,indent=2));print('PUSCH_UCI_PASS',name,'G',lens,'erasures',tx_plan['erased'],'payload',tb,'CSI2',derived,'raw errors',hard,flush=True);return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('cases',nargs='+',choices=list(CASES));ap.add_argument('--receiver-only-check',action='store_true');args=ap.parse_args();driver=os.environ.get('VORTEX_DRIVER','simx')
    for name in args.cases:run_case(name,driver,args.receiver_only_check)
if __name__=='__main__':main()
