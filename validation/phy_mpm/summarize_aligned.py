import re,json,csv,sys
from pathlib import Path
from collections import Counter
root=Path(sys.argv[1]);cases=['encoding','decoder24','decoder50','decoder224','estimation','symbol','measurement','measurement_aerial1','llr_xsai','llr_aerial','fft']
def kv(s):return {k:(int(v) if v.isdigit() else v) for k,v in re.findall(r'(\w+)=([^\s]+)',s)}
def parse(case,kind):
    text=(root/f'{case}-{kind}.log').read_text(encoding='utf-8');lines=text.splitlines();assert any('PASSED!' in s for s in lines),(case,kind)
    rows=[];stages=[];measure=[];ends={};tag=None;prev=None;d=None
    for s in lines:
        if s.startswith('MODULE_BEGIN '):tag=kv(s)['name']
        if s.startswith('MODULE_END '):ends[ kv(s)['name'] ]=kv(s)['cycles'];tag=None
        if s.startswith(('OAI_MEASURE ','AERIAL_MEASURE ')):measure.append(json.loads(s.split(' ',1)[1]))
        if s.startswith('MPM_BASE '):prev=kv(s)
        if s.startswith('DETAIL '):
            d=kv(s)
            if case!='encoding':
                assert prev and d['name']==prev['name'];rows.append(({**prev,**d},tag));prev=None;d=None
        if s.startswith(('STAGE ','FRONT_STAGE ')):
            b=kv(s);stages.append((b['name'],b['cycles'],b['instrs']))
            if d is not None:
                assert d['name']==b['name'];rows.append(({**d,**{'cycles':b['cycles'],'instrs':b['instrs']}},tag));d=None
    return rows,stages,measure,ends
data={}
for c in cases:
    base=parse(c,'base');seq=[parse(c,'detail-'+str(i)) for i in range(1,4)]
    for current in seq:
        assert current==seq[0],(c,'repeat variance')
        assert current[1:]==base[1:],(c,'baseline response changed')
        rows,stages,measure,ends=current
        if stages:assert [(d['name'],d['cycles'],d['instrs']) for d,_ in rows]==stages,(c,'cycle check failed')
        if measure:assert [d['cycles'] for d,_ in rows]==[n for m in measure for x in m['cycles'] for n in x],c
        if ends:assert all(sum(d['cycles'] for d,t in rows if t==n)==v for n,v in ends.items()),c
    data[c]=seq[0][0]
def agg(c,pred=lambda d,t:True,num=1):
    rows=[d for d,t in data[c] if pred(d,t)];assert rows
    d=Counter()
    for r in rows:d.update({k:v for k,v in r.items() if isinstance(v,int)})
    c=d['core_cycles'];p=lambda n,m:100*n/m if m else None
    return [d['cycles']/num,d['instrs']/num,p(d['active_warps'],c*4),p(d['issued_threads'],d['issued_warps']*32),p(d['sched_idle'],c),p(d['stall_scrb'],c),p(d['stall_alu'],c),p(d['stall_lsu'],c),p(d['icache_reads']-d['icache_miss'],d['icache_reads']),p(d['dcache_reads']-d['dcache_miss_r'],d['dcache_reads']),p(d['dcache_writes']-d['dcache_miss_w'],d['dcache_writes']),p(d['divergence'],d['branches']),d['load_lt']/d['loads'] if d['loads'] else None,d['lmem_bank_st']/num,d['dcache_bank_st']/num]
data_rows=[
 ('DLSCH 编码','Aerial native','50 RB / MCS9 / BG1 Z224 / 2 CB / 9480 bit / 14400 coded bits; same fixed encoding vector',agg('encoding')),
 ('ULSCH 译码（50 RB）','Aerial native','50 RB / MCS14 / BG1 Z384 / 2 CB / 16136 bit / 30000 LLR / BPSK AWGN 20 dB / 8-bit / max 5 / 1 actual; independently generated random input',agg('decoder50')),
 ('ULSCH 译码（24 RB）','Aerial-derived single-CB','24 RB / MCS14 / BG1 Z384 / 1 CB / 7808 bit / 14400 LLR / BPSK AWGN 20 dB / 8-bit / max 5 / 1 actual; no CB CRC',agg('decoder24')),
 ('ULSCH 译码（参考）','Aerial native','50 RB / MCS9 / Z224 / 2 CB / 9480 bit / 14400 LLR / noiseless; magnitude differs from XSAI reference',agg('decoder224')),
 ('PUSCH 信道估计','Aerial native, size matched','50 RB / 13 symbols / 3 DMRS / 1Rx 1L / LS averaged over pilots, WFreq4 interpolation and residual noise; differs from XSAI per-DMRS estimate+measurement',agg('estimation',lambda d,t:d['name'].startswith('rx_'))),
 ('PUSCH 信道估计（不含噪声）','Aerial native diagnostic','Same inputs; RX DMRS, LS, interpolation only',agg('estimation',lambda d,t:d['name'] in ('rx_dmrs','rx_ls_estimate','rx_wfreq4_interp'))),
 ('PUSCH 符号处理','Aerial native, size matched','50 RB / 106 carrier / 13 symbols / 3 DMRS / 1Rx 1L / 16QAM / 6900 valid RE, 27600 LLR; native half arithmetic and 5 stages',agg('symbol')),
 ('PUSCH 信道测量','XSAI-compatible device path','50 RB / 106 carrier / FFT2048 / 13 symbols / 1Rx 1L / first DMRS / xorshift seed20261022; 3 calls mean, exact OAI reference',agg('measurement',lambda d,t:d['name'] in ('meas_stage0','meas_stage1','meas_stage2','meas_stage3'),3)),
 ('PUSCH 信道测量（Aerial）','Aerial native, size matched','50 RB / 106 carrier / 1Rx 1L / first DMRS / 1 H snapshot; RSSI RSRP SINR vs different OAI semantics; 2 calls mean',agg('measurement_aerial1',num=2)),
 ('PUSCH LLR','XSAI-compatible device path','600 RE / 16QAM / 2400 output INT16 LLR / seed20261022 / input 608 padded / exact fixed-point formula',agg('llr_xsai')),
 ('PUSCH LLR（Aerial）','Aerial native arithmetic, size matched','600 RE / 16QAM / 2400 output FP16 LLR / one non-DMRS symbol / write each output once; no equalization or descrambling',agg('llr_aerial')),
 ('DFT','XSAI-compatible device path','2048-point INT16 / Q15 / scale1 / seed20261022 / exact original RVV reference',agg('fft',lambda d,t:t=='DFT_Q15')),
 ('IDFT','XSAI-compatible device path','2048-point INT16 / Q15 / scale1 / seed20261022 / exact original RVV reference',agg('fft',lambda d,t:t=='IDFT_Q15')),
 ('DFT（Aerial）','Aerial FP32 workload matched','2048-point FP32 complex / unitary / same IQ samples converted to FP32; independent FP64 reference',agg('fft',lambda d,t:t=='DFT_FP32')),
 ('IDFT（Aerial）','Aerial FP32 workload matched','2048-point FP32 complex / unitary / same IQ samples converted to FP32; independent FP64 reference',agg('fft',lambda d,t:t=='IDFT_FP32')),
]
metric=['周期/任务','退休指令/任务','Warp 占用率 (%)','SIMT 利用率 (%)','调度器空闲 (%)','数据依赖停顿 (%)','ALU 停顿 (%)','LSU 停顿 (%)','I-cache 命中 (%)','D-cache 读命中 (%)','D-cache 写命中 (%)','分支发散 (%)','平均加载延迟 (cycle)','局部存储冲突/任务','D-cache Bank 停顿/任务']
def fmt(i,v):
    if v is None:return 'N/A'
    if i in (0,1,13,14):return f'{v:,.0f}' if v==int(v) else f'{v:,.1f}'
    return f'{v:.2f}'+('%' if 2<=i<=11 else '')
def table(rows):
    result=['| 模块 | '+' | '.join(metric)+' |','| --- | '+' | '.join(['---:']*len(metric))+' |']
    for n,_,_,v in rows:result.append('| '+n+' | '+' | '.join(fmt(i,x) for i,x in enumerate(v))+' |')
    return '\n'.join(result)
regular=[r for r in data_rows if r[0] in ('DLSCH 编码','ULSCH 译码（50 RB）','PUSCH 信道估计','PUSCH 符号处理','PUSCH 信道测量','PUSCH LLR','DFT','IDFT')]
report='''# Vortex 与 XSAI Benchmark 对齐复测（2026-12-07）

统一 Vortex SimX 2 核、4 Warp/核、32 线程/Warp、128线程/Block；Vortex `7fe1936`、Aerial `4f65f97`、移植源 `47a70a4`。11 类驱动分别执行一轮关闭详细计数、三轮开启，全部正确性验证通过。每个驱动三轮原始 MPM 计数一致，开启与关闭计数的对应阶段周期一致（CPU host直接报告退休指令时也核验指令数）。仅设备模型周期；2.2 GHz 是假设频率换算，不是 FPGA 实测。编码、译码、估计、符号处理采取 Aerial 原生或 Aerial 派生运行路径；测量、LLR、DFT/IDFT 另提供 XSAI 兼容路径以严格匹配固定点口径。兼容路径不能标为原版 Aerial CUDA 算法。原始源码未覆盖。

## 主要周期结果

| 模块 | 路径 | 周期 | 2.2GHz 换算 μs | 退休指令 | 正确性 |
|---|---|---:|---:|---:|---|
'''
for n,kind,_,v in data_rows:report+=f'| {n} | {kind} | {fmt(0,v[0])} | {v[0]/2200:.3f} | {fmt(1,v[1])} | PASS |\n'
report+='\n## 各模块实际条件\n\n| 模块 | 条件与限制 |\n|---|---|\n'+''.join(f'| {n} | {scope} |\n' for n,_,scope,_ in data_rows)+'\n## 八项横向对照的 MPM 指标\n\n'+table(regular)+'\n\n## 全部测试的 MPM 指标\n\n'+table(data_rows)+'''\n\n## 仍不能严格等同的边界\n\n- 信道估计：XSAI 对三个 DMRS 分别调用估计，并在每个 DMRS 内执行接收功率/SNR 等测量。Aerial 当前静态 SISO 实现先汇总三个 DMRS 的 LS，再进行一次 Wiener 插值和残差噪声估计。两者输入规模对齐但运算及计时边界不同。不能简单相减或将两模块强行相加声称完全相同。\n- 符号处理：有效 RE、调制和符号数一致；Aerial 的内部 FP16/FP32、融合计算、输出布局与 XSAI INT16 定点路径不同。\n- 译码：50 RB 参数采用历史 XSAI 性能日志的 Z384/16136bit/30000 LLR，24 RB 采用 XSAI 默认的资源参数及同一 TBS 计算规则（7808 bit），随机 payload/AWGN 独立生成；不同 RNG 或精度实现不承诺同一输入字节。单 CB 24 RB 复用同一 LDPC 算法，仅调整单 CB 速率恢复及调度，跳过不适用的 CB CRC。\n- DFT/IDFT 与 LLR 的 Aerial native 版本仅对齐规模，精度保持原生浮点格式；XSAI-compatible 版本在 Vortex 上执行，不在 CPU 上计算。\n- MPM 数据按原始事件总数和对应分母汇总；没有访问的指标为 N/A。事件存在不同统计分母，不能当作互斥的周期分解。\n'''
(root/'summary.md').write_text(report,encoding='utf-8-sig')
with (root/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['模块','测试实现','测试条件',*metric,'2.2GHz换算μs','正确性']);w.writerows([n,k,s,*v,v[0]/2200,'PASS'] for n,k,s,v in data_rows)
print('\n'.join(f'{n}: {fmt(0,v[0])} cycle {v[0]/2200:.3f} us {fmt(1,v[1])} instr' for n,_,_,v in data_rows))
