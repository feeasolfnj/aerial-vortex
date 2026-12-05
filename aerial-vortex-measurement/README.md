# PUSCH 信道测量移植（CPU + Vortex，2026-11-26）

本目录包含两套独立设备测量实现：OAI `measurement` benchmark 的完整计算区域，以及 Aerial cuPHY 的 RSSI/RSRP/SINR 指标计算。它们使用不同的功率定义和数据格式，不应将两个计数视作等工作量的测量。

## 1. OAI benchmark 计算区域

以 `work/xsai-module-benchmark/src/standalone.c` 的 `kind==1` 为边界，用本地 XSAI 公开源代码 `nr_measurements_gNB.c`、`signal_energy.c`、`dB_routines.c` 核对。派生部分遵循 OAI Public License 1.1；`manifest.json` 记录原文件哈希。默认用原 benchmark 的 xorshift32、50 RB、FFT 2048、106 RB 载波、13 符号、1Rx/1Layer、首个 DMRS、增益 1，保留原始数据生成顺序（包含四个接收槽、完整信道平面、扰码、分 RB 噪声）。执行以下四个原生 Vortex Kernel：

1. 计算每层每接收天线的信道能量，以及所有 PUSCH 符号的 IQ 功率；四条独立 FP32 累加序列保持原 SSE 计算次序。
2. 按浮点次序合并并除以采样数，处理物理载波跨 FFT 末尾的两段功率加权。
3. 按天线汇总接收功率、噪声 RB 平均值、信道功率，保留首符号清零/后续测量累加状态与 `average_u32` 的八路 uint32 累加语义。可安全使用 32 位除法时避免 RV32 软件 64 位除法，大数据仍走完整 64 位计算。
4. 使用原始 256 项 dB 表计算数字功率、RSSI dBm、wideband CQI。

独立参考由 `prepare.py` 提取原始 OAI `signal_energy_nodc`、`average_u32`、`dB_fixed`、`dB_fixed2`，映射成原生 SSE/AVX2 后编译为 x86 测试库；外层几何与汇总按源码独立表达。实际计算由 Vortex 完成，x86 参考仅用于比对。默认连续 50RB 范围与原 benchmark 一致。跨 FFT 边界测试使用正确的两段加权，因原 benchmark 的坐标条件不是对任意分配的通用循环检测，不声称这一扩展与其潜在越界行为逐位一致。

默认 benchmark 的 `n0_power_tot` 原始初值为 0，所以 CQI=127 是原始零噪声分母的哨兵，不是实际 PUSCH 信噪比为 127 dB；另测非零分母、负 CQI、零信道、后续 DMRS 累加、高位累加、不同 RB/天线及跨边界。独立 `gNB_I0_measurements` 产生空闲 RB 噪声的背景流程不属于本 benchmark 计时区域，本模块消费原本传入的分 RB 噪声并验证保持不变。当前默认输入限制排除 -32768（原 int16 双极端会有平方和溢出），不包含日志、主机统计包装或实时调度的时间。没有联接 `bench.py` 的统一入口，使用独立复现驱动。

## 2. Aerial 原生测量

对照本机 Aerial `4f65f97` 的 `cuPHY/src/cuphy/pusch_rssi/pusch_rssi.cu`：保留每 DMRS、每 Rx 的 RSSI、全槽及首段 DMRS RSSI、全槽及早期 RSRP、均衡前噪声与 SINR、根据最后一个信道估计的 `ReeDiagInv` 计算均衡后噪声及 SINR 的定义。RSSI 是分配子载波能量之和对 DMRS 符号求平均并对 Rx 天线求和（源实现未除以子载波数）；RSRP 除以子载波数、天线数和 H 时间快照数，但不除以层数。均衡后 SINR 为平均逆误差精度的对数。同一 UE 的多个层可由独立测量接口计算，但不是已实现 MIMO 接收机的声明。

原 CUDA Warp/跨 CTA atomic 累加换成两阶段 Vortex 原生归约：各信号片段一个工作组并行求和，再集中归约和 dB 转换。输入为原版风格 FP16 IQ、FP32 H、逆 Ree 和前均衡噪声 dB；保留零功率对应无穷值。由于归约顺序、FP32/FP16 差异，不承诺 CUDA 位级相同。所有独立测试通过 NumPy FP64 参考；最大有限 dB 误差小于 2.3e-6。

此外已将同一设备测量代码直接接到 `../aerial-vortex-official-notebook` 的 273RB/MCS2 接收链（两新增可选阶段15、16）。先前接收链的信道和噪声设备缓冲区直接传入测量，采用单层对角噪声加权 MMSE 对应的逆 Ree 及 Aerial 的 bias cap 10、误差精度 cap 10000、噪声报告修正 +0.5 dB。该噪声输入仍来自先前移植的残差估计，而非完整原版 CUDA 多天线协方差估计。独立验证从设备读出真实 IQ/H/noise 后计算参考，测量不依赖该参考结果。前述原版 notebook 不改源码；只减少 SNR/slot 数。

## 3. 实际测试记录

| 测试 | Vortex SimX 周期 | Vortex RTLsim 周期 | 验证 |
|---|---:|---:|---|
| OAI 50RB 默认 benchmark | 33,218 | 33,223 | SimX 3 个种子、每种3次；RTLsim默认种子3次；所有字段完全一致 |
| Aerial 50RB/3DMRS/1Rx 独立测量 | 27,867 | 27,767.5 | 全部 dB 输出与独立参考一致至浮点容差 |
| Aerial 273RB/1DMRS/2Rx 独立测量 | 41,692 | — | 通过 |
| Aerial 273RB 实际链路内新增测量（20 dB） | 59,001 | — | Fused/Separable 两条路径一致，TB 与 CRC 正确 |

OAI 默认 seed 20261022: 信道功率 2,890,868、接收功率 2,791,900、平均 RB 噪声 1,399、数字功率 64 dB、RSSI -30 dBm、CQI=127（零分母哨兵）。Aerial 链路实测：总 RSSI 40.1733 dB、RSRP 1.9858 dB、均衡前噪声 -19.8864 dB、均衡前 SINR 21.8722 dB、均衡后 SINR 25.3969 dB；与独立参考的最大绝对误差约 1.74e-6 dB。信号没有实际 RF 增益校准，不将 Aerial dB 误称为 dBm。

SimX 9 项 OAI、4 项 Aerial，RTLsim 两项代表测试均通过。配置为2核、4 Warp/核、32线程/Warp。计数为各阶段各核最大 MCYCLE 增量之和，不包含主机传输、测试核验及软件仿真器耗时，也不是 FPGA 真实延迟。没有加载 NVIDIA CUDA Runtime。默认 50RB OAI 试验的阶段周期为 26,071、1,362、4,241、1,544。降低64位除法调用的时钟周期从首版47,384降为33,218（29.9%），整数结果保持不变。

## 4. 复现入口

### Aerial 原生验证（推荐，不依赖 XSAI）

```bash
export AERIAL_SDK=$HOME/aerial-cuda-accelerated-ran
export VORTEX_MEAS_ROOT=$HOME/vortex-measurement-aerial-only
bash build.sh --aerial-only
bash run.sh --aerial-only
VORTEX_DRIVER=rtlsim bash run.sh --aerial-only --quick
```

只运行 Aerial 两个设备测量阶段，不编译、不加载 OAI 参考库，也不需要其测试数据。RSSI、全槽 RSSI 与早期 HARQ RSSI 对照官方 `5GModel/nr_matlab/shared/measureRssi.m`；RSRP 和均衡前后 SINR 按 `detPusch.m` 与 `cuPHY/test/pusch_rssi/test_pusch_rssi.cpp` 的测量定义检查。噪声及逆 Ree 作为输入，不声称验证了完整噪声估计算法。使用 `AERIAL_REFERENCE_ENGINE=matlab` 或 `octave` 可直接调用未修改的官方 `measureRssi.m`；默认 `auto` 优先选择已安装引擎，无引擎时使用独立 FP64 数学参考，结果 JSON 记录其来源和官方文件 SHA256。这个回退不是执行 MATLAB 源文件的证据。主机参考校验不混入设备周期。原有 OAI 兼容验证使用下方命令，仅在需要与 XSAI 固定点结果比较时使用。

### 旧 XSAI 兼容路线

本机 Ubuntu-22.04 WSL 中：

```bash
cd $REPO_ROOT/aerial-vortex-measurement
bash build.sh
bash run.sh
VORTEX_DRIVER=rtlsim VORTEX_CP_POLL_TIMEOUT_S=90 bash run.sh --quick
cd ../aerial-vortex-official-notebook
bash build.sh 273 2
VORTEX_ENABLE_MEASUREMENT=1 VORTEX_RB=273 VORTEX_MCS=2 VORTEX_CP_POLL_TIMEOUT_S=90 bash run.sh --snr 20 --slots 1
```

`measurement-simx.json`、`measurement-rtlsim.json` 及日志为独立测量记录，链路文件见 `../aerial-vortex-official-notebook/evidence/rb273-mcs2/notebook-measurement-simx-1slots.json`。旧不含测量的 notebook 结果文件没有被覆盖。当前多 UE、完整协方差噪声算法、FAPI 正式报告和原版 RSSI/RSRP C++ ABI 集成仍待做。
