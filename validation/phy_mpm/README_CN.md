# Aerial-Vortex 物理层 MPM 性能分析与 XSAI 负载对齐

本目录集中保存 2026-12-06 至 12-07 的性能分析工具、测试条件和测量结果，
不替换已有移植内核。所有测试执行 Vortex SimX 设备程序；宿主负责准备输入、
提交任务、读取 MPM、核对参考答案和生成报告。

## 测试范围

统一配置为 2 核、4 Warp/核、32 线程/Warp、128 线程/Block。
八项传统 PHY 指标覆盖完整编码、译码、信道估计、信道测量、符号处理、
独立 LLR、DFT、IDFT。原版 Aerial 派生路径和 XSAI 兼容定点路径分开统计；
不把兼容实现误标为 NVIDIA 原版算法。译码还分别测 24 RB、50 RB 及 Zc224
参考场景，测量与变换包含原生浮点对照。

- [12-07 对齐测试结果与每项具体条件](evidence/20261207/summary.md)
  · [CSV](evidence/20261207/metrics.csv)
- [12-06 原始性能分析结果](evidence/20261206/summary.md)
  · [CSV](evidence/20261206/metrics.csv)
- [12-04 编码微架构专项](../ldpc_perf/REPORT_CN.md)

## 环境准备

按[操作手册](../../BENCHMARK_GUIDE_CN.md)及[固定版本说明](../../REPRODUCIBILITY.md)
准备 Linux/WSL2、Vortex `7fe1936`、LLVM Vortex v3.0.1、Aerial `4f65f97`、
g++、Python 3、NumPy/h5py。需要已构建的 **2 核/4 Warp/32 线程** SimX runtime、
设备内核和各模块资产。使用原模块的构建脚本与参考生成流程，编码采用
`VORTEX_FULL_BLOCK_THREADS=128 VORTEX_FULL_BUILD_ONLY=1` 构建完整编码阶段，
并按 [Sweep 说明](../../aerial-ldpc/full/SWEEP.md)准备相应并行校验阶段。
译码使用 parallel 版本设备内核，符号处理及前端使用 128 线程/Block。
信道测量和 FFT 必须准备完整构建（包括 XSAI/OAI 固定点独立参考），不能
仅使用 `--aerial-only` 构建然后声称已复现全部指标。

脚本默认使用原构建脚本的历史资产目录，所有路径均可通过环境变量指定。
下面右栏是默认位置（Linux/WSL 的 HOME）：

| 环境变量 | 默认值 |
|---|---|
| `VORTEX_ROOT` | `$HOME/vortex` |
| `VORTEX_TOOLS` | `$HOME/vortex-tools` |
| `VORTEX_RUNTIME` | `$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime` |
| `AERIAL_SDK` | `$HOME/aerial-cuda-accelerated-ran` |
| `AERIAL_FULL_DATA` | `$HOME/vortex-aerial-full-20261125` |
| `AERIAL_FULL_KERNELS` | `$AERIAL_FULL_DATA/sweep-kernels/nt128` |
| `VORTEX_SYMBOL_DATA` | `$HOME/vortex-aerial-symbol-20261125` |
| `VORTEX_DECODER_DATA` | `$HOME/vortex-aerial-decoder-20261125` |
| `VORTEX_FRONTEND_DATA` | `$HOME/vortex-aerial-frontend-20261125` |
| `VORTEX_MEAS_DATA` | `$HOME/vortex-measurement-20261126` |
| `VORTEX_FFT_DATA` | `$HOME/vortex-fft-20261126` |
| `AERIAL_PROFILE_PYTHON_DEPS` | `$HOME/vortex-aerial-ldpc-20261125/python-deps` |
| `AERIAL_PHY_PROFILE_OUT` | `$HOME/vortex-phy-mpm` |
| `AERIAL_PHY_PROFILE_LOGS` | `$AERIAL_PHY_PROFILE_OUT/logs-original` |
| `AERIAL_ALIGNED_OUT` | `$AERIAL_PHY_PROFILE_OUT/aligned` |
| `AERIAL_ALIGNED_LOGS` | `$AERIAL_ALIGNED_OUT/logs` |

Python 依赖也可装在已激活的虚拟环境。前端测试要求 `link50-front-selective` 资产；
译码测试要求原 `stage-parallel-*.vxbin` 和 `z224` 资产；符号处理要求
`seed20261022` 与 `link50` 资产。缺少所需文件时先按相应模块 README 构建。
换用不同资产路径时应指定新的输出目录，避免复用旧符号链接。

## 复现对齐实验

在仓库根目录运行：

```bash
python3 validation/phy_mpm/run_aligned.py prepare
python3 validation/phy_mpm/run_aligned.py all
python3 validation/phy_mpm/summarize_aligned.py "${AERIAL_ALIGNED_LOGS:-${AERIAL_ALIGNED_OUT:-${AERIAL_PHY_PROFILE_OUT:-$HOME/vortex-phy-mpm}/aligned}/logs}"
```

`prepare` 在输出目录编译独立 MPM host、生成 24/50 RB 译码输入及单符号
LLR 检查程序，不修改原始设备内核或原始参考数据。每个驱动运行一次基础计数
和三次详细计数，共 44 次。也可仅运行指定模块：

```bash
python3 validation/phy_mpm/run_aligned.py encoding
python3 validation/phy_mpm/run_aligned.py decoder24 decoder50
python3 validation/phy_mpm/run_aligned.py estimation symbol
python3 validation/phy_mpm/run_aligned.py measurement measurement_aerial1
python3 validation/phy_mpm/run_aligned.py llr_xsai llr_aerial fft
```

完整汇总需要所有驱动日志。生成结果在日志目录的 `summary.md` 与 `metrics.csv`。
历史表格保存在 `evidence/`，不会被新测量覆盖。

2026-12-07 整理入仓后，使用现有固定版本开发环境重新执行了
`prepare`、`all` 和 `summarize_aligned.py`。44 次运行全部通过，
生成的 CSV 与 12-07 归档 CSV 逐字节一致；未宣称完成全新机器部署验证。

12-06 的旧工作量诊断可通过 `profile_hosts.py prepare`、
`profile_hosts.py prepare-llr` 和
`profile_hosts.py symbol decoder estimation measurement fft llr` 复测。
旧报告中的编码对照采用 12-04 编码专项的历史数据。

## 数据如何得出

设备每阶段前后读取 `vx_device_mpm_query`，执行周期取各核 MCYCLE 差值最大值，
退休指令统计取各核计数差值之和。详细指标包括 Warp 占用率、活跃线程利用率、
调度器空闲、数据依赖停顿、ALU/LSU 资源停顿、Cache 命中率、分支发散、
平均加载延迟与局部存储体冲突。百分比由累计事件与对应分母计算；
它们并非互斥的时间分解。基础轮与详细轮检查周期一致性，
参考输出检查未通过的运行不会被汇总为 PASS。

周期是模拟设备时钟周期，使用 2.2 GHz 只是 `cycles / 2200` 的微秒换算，
不是实际 FPGA 延迟或物理锁频。跨架构对比的有效范围详见 12-07 报告：
负载对齐不代表精度、算法及计时边界完全相同。
