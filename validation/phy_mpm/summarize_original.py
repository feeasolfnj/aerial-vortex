#!/usr/bin/env python3
import re,json,sys,csv
from pathlib import Path
from collections import Counter

root=Path(sys.argv[1]); names=['symbol','decoder','estimation','measurement','fft','llr']
def kv(line):
    return {k:int(v) if v.isdigit() else v for k,v in re.findall(r'(\w+)=([^\s]+)',line)}
def parse(case,kind):
    lines=(root/f'{case}-{kind}.log').read_text(encoding='utf-8').splitlines()
    end={'measurement':'VORTEX_MEASUREMENT_PASSED!','fft':'ALL_FFT_PASSED!'}.get(case,'PASSED! errors=0')
    assert any(s.startswith(end) for s in lines),(case,kind,'failed')
    m=[]; stages=[]; tag=None; prev=None; module_ends={}; measures=[]
    for s in lines:
        if s.startswith('MODULE_BEGIN '):tag=kv(s)['name']
        if s.startswith('MODULE_END '):
            assert tag==kv(s)['name'] and ' PASS ' in s
            module_ends[tag]=int(kv(s)['cycles']) if ' cycles=' in s else json.loads(kv(s)['details']);tag=None
        if s.startswith('AERIAL_MEASURE '):measures.append(json.loads(s.split(' ',1)[1]))
        if s.startswith(('STAGE ','FRONT_STAGE ')):
            d=kv(s);stages.append((d['name'],d['cycles'],d['instrs']))
        if s.startswith('MPM_BASE '):prev=kv(s)
        elif s.startswith('DETAIL '):
            d=kv(s);assert prev and prev['name']==d['name'];m.append(({**d,**prev},tag));prev=None
    assert prev is None
    return m,stages,module_ends,measures
def flatten(x):
    if isinstance(x,int):return [x]
    if isinstance(x,dict):return [v for d in x.values() for v in flatten(d)]
    raise TypeError(x)
data={}
for case in names:
    a=parse(case,'base'); cs=[parse(case,'detail-'+str(i)) for i in (1,2,3)]
    for b in cs:
        assert a[1:]==b[1:], (case,'base changed')
        assert b==cs[0],(case,'repeat changed')
        m,stages,ends,measures=b
        assert all(d['cores']==2 and d['warps']==4 and d['threads']==32 and d['issue_width']==1 for d,_ in m)
        if stages:
            assert [(d['name'],d['cycles'],d['instrs']) for d,_ in m]==stages,(case,'MPM mismatch')
        if ends:
            for key,v in ends.items():assert sum(d['cycles'] for d,t in m if t==key)==sum(flatten(v)),(case,key)
        if measures:
            assert [d['cycles'] for d,t in m]==[v for a in measures for r in a['cycles'] for v in r]
    data[case]=cs[0][0]

def select(case,pred=lambda d,t:True):return [d for d,t in data[case] if pred(d,t)]
def agg(rows,num=1):
    assert rows
    d=Counter()
    for r in rows:d.update({k:v for k,v in r.items() if isinstance(v,int)})
    c=d['core_cycles'];pct=lambda x,y:100*x/y if y else None
    return [d['cycles']/num,d['instrs']/num,pct(d['active_warps'],c*4),pct(d['issued_threads'],d['issued_warps']*32),pct(d['sched_idle'],c),pct(d['stall_scrb'],c),pct(d['stall_alu'],c),pct(d['stall_lsu'],c),pct(d['icache_reads']-d['icache_miss'],d['icache_reads']),pct(d['dcache_reads']-d['dcache_miss_r'],d['dcache_reads']),pct(d['dcache_writes']-d['dcache_miss_w'],d['dcache_writes']),pct(d['divergence'],d['branches']),d['load_lt']/d['loads'] if d['loads'] else None,d['lmem_bank_st']/num,d['dcache_bank_st']/num]
rows={
 'DLSCH 编码':[54912,21641,83.88,80.88,79.89,28.52,0.0,0.0,97.40,80.11,3.30,11.77,46.31,2786,2753],
 'ULSCH 译码':agg(select('decoder')),
 'PUSCH 信道估计':agg(select('estimation',lambda d,t:d['name'] in ('rx_dmrs','rx_ls_estimate','rx_wfreq4_interp','rx_noise_estimate'))),
 'PUSCH 符号处理':agg(select('symbol')),
 'PUSCH 信道测量':agg(select('measurement'),2),
 'PUSCH LLR 计算':agg(select('llr',lambda d,t:d['name']=='equalize_llr_fused')),
 'DFT':agg(select('fft',lambda d,t:t=='DFT')),
 'IDFT':agg(select('fft',lambda d,t:t=='IDFT')),
}
supplement={n:agg(select('fft',lambda d,t:t==n)) for n in ['Aerial_DFT','Aerial_IDFT']}
metrics=['执行周期/任务','退休指令数/任务','Warp 占用率 (%)','SIMT 线程利用率 (%)','调度器空闲比例 (%)','数据依赖停顿 (%)','ALU 资源停顿 (%)','LSU 资源停顿 (%)','指令 Cache 命中率 (%)','数据 Cache 读命中率 (%)','数据 Cache 写命中率 (%)','分支发散率 (%)','平均加载延迟 (cycle)','局部存储体冲突停顿计数/任务','数据 Cache Bank 停顿计数/任务']
def fmt(i,v):
    if v is None:return 'N/A'
    if i in (0,1,13,14):return f'{v:,.0f}' if v==int(v) else f'{v:,.1f}'
    return f'{v:.2f}' + ('%' if i<12 else '')
def table(items):
    s=['| 性能指标 | '+' | '.join(items)+' |','| --- | '+' | '.join(['---:']*len(items))+' |']
    for i,n in enumerate(metrics):s.append('| '+n+' | '+' | '.join(fmt(i,v[i]) for v in items.values())+' |')
    s.append('| 功能正确性 | '+' | '.join(['PASS']*len(items))+' |');return '\n'.join(s)
report='''# Vortex 八项物理层模块微架构性能分析（2026-12-06）

## 实验配置

SimX，2 核、4 Warp/核、32 线程/Warp、128 线程/Block（256 个硬件线程容量），发射宽度 1。编码为 12 月 4 日已核验数据，其余七项本轮补测，均使用固定种子和原有独立参考。六类测试驱动各一轮关闭详细采集、三轮开启，核对每阶段设备周期、验证输出及三轮详细原始计数。FFT 和测量原有基础驱动仅记录周期，其他驱动还核对退休指令数。

## 统一指标汇总

'''+table(rows)+'''

## 各模块计时边界与正确性

| 模块 | 任务与范围 |
| --- | --- |
| DLSCH | 50 RB、MCS9、BG1/Zc224、2 CB、9480 bit TB，完整编码；14400 bit 输出逐位一致。沿用已有 `validation/ldpc_perf/REPORT_CN.md`。 |
| ULSCH | 50 RB、16-QAM、link50、BG1/Zc352、2 CB、14856 bit TB；速率恢复、LDPC 译码、CB CRC、TB CRC；最终 payload 无错误。 |
| PUSCH 信道估计 | 50 RB、单层单天线、频率选择性信道；接收 DMRS 生成、LS 估计、Wiener 插值、噪声参考，不含 TX、信道施加、符号处理或译码；相应参考检查零超容差元素。 |
| PUSCH 符号处理 | 50 RB、16-QAM、13符号、6900有效RE、27600 LLR；清零、均衡系数、融合均衡与软解调、LLR格式转换、解扰；严格参考比较无错误。 |
| PUSCH 信道测量 | Aerial 50 RB、单天线单层、3 DMRS、3 信道快照，RSSI/RSRP/SINR；每轮两次测量取平均，比例按原始事件总量计算；独立 FP64 和官方模型 RSSI 检查均通过。 |
| PUSCH LLR | 诊断夹具：对预先均衡的 FP16 数据及权重，复用同一 16-QAM 解调数学操作与输出布局，去除复数均衡乘加；7800总位置、6900有效RE、27600有效LLR。与原符号处理参考逐位相符。单独计时包含 LLR 计算及对应输出写入，不计均衡、格式转换、解扰。该数据不是原融合内核独占周期，也不能与完整符号处理相加。 |
| DFT / IDFT | XSAI 2048点 Q15（最终缩放=1），单次复数变换、4096个INT16分量与独立原版 RVV 参考逐位一致。 |

## Aerial 原生 50 RB（600点）DFT-s-OFDM Bluestein 补充对照

以下为原生浮点变换路径，FP32、unitary，与 Aerial 官方独立数学模型比较，归一化最大误差均低于 3e-6。与 2048 点 Q15 并非同一工作量。

'''+table(supplement)+'''

## 统计口径

- 执行周期为每阶段各核 MCYCLE 差值的最大值之和，退休指令数为各核统计总和；不包括宿主传输、参考比较或宿主模拟器墙钟时间。计数为设备模型周期，不代表真实 FPGA 频率。
- 率类指标按总事件/总分母计算，而不是各子阶段的百分比平均。Cache 指标按各级请求/缺失；平均加载延迟为 load_lt/loads；冲突计数为事件计数。
- 这些统计量分母与粒度不同，且可能重叠，不能相加成为100%的耗时分解。ALU/LSU停顿为零不代表无计算/访存等待。MPM 通过已验证的 SimX 每次启动复位/累计规则采集。
- 详细测试不改变已有设备内核（LLR独立诊断例外，原融合内核保留）；Host 采集由可选开关启用。原始日志保存在同目录。
'''
(root/'summary.md').write_text(report,encoding='utf-8-sig')
with (root/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['性能指标',*rows]);w.writerows([n,*[fmt(i,v[i]) for v in rows.values()]] for i,n in enumerate(metrics));w.writerow(['正确性',*['PASS']*len(rows)])
print(report)
