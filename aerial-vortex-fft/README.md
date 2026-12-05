# DFT / IDFT 与 OFDM：CPU + Vortex 原生移植（2026-11-26）

## 实现范围

- **XSAI benchmark**：2048 点复数 INT16 定点 DFT/IDFT，保持原 K3 RVV 的 Q15 旋转因子、各级缩放、32 位环绕、舍入、饱和及可选最终缩放。三个 Vortex kernel 完成位反转装载、8 级本地蝶形、两级融合以及最后一级和输出缩放。不调用 CPU FFT。
- **Aerial 浮点变换**：128、256、512、1024、2048、4096、8192 点 FP32 复数 FFT/IFFT。支持不缩放、逆向 1/N 缩放和正逆均 1/sqrt(N) 缩放。
- **Aerial DFT-s-OFDM**：`channel_eq.cu` 使用 Bluestein 快速变换；这里保留相同数学变换，使用 Vortex 原生 chirp 乘法、补零、FFT、频域乘积、逆 FFT 和后处理。测试长度取自 SDK `dft_s_ofdm_bluestein_workspace.hpp` 的 53 项 PRB 表（12–3240 点），不是人工选择的少量测试长度。CPU 仅建立 chirp 和旋转因子等常量表，所有数据变换在 Vortex 执行。
- **时域 OFDM 前端**：频域有效子载波栅格扩展至 FFT 栅格、IFFT、添加 CP；接收端去 CP、FFT、提取有效子载波。支持批量 OFDM 符号及每符号 CP 长度。

十三个设备阶段见 `kernel.cpp`，宿主队列、内存与周期计数见 `host.cpp`，调用 API 见 `backend.py`。原 Aerial SDK 和已验证的原有频域 notebook 后端未改动。

## 计算正确性和计时

固定 Vortex 2 核 × 4 Warp/核 × 32 线程/Warp，每 block 128 线程。

定点 oracle 用 LLVM 编译真实 XSAI `oai_rvv_fft2048_packed_i32`（原源文件未修改），在 QEMU 7.2 RVV 1.0、VLEN 256 下执行。输入直接遵循 `xsai-module-benchmark/src/bench.c` 的 xorshift32 和值域，额外加入 6 类边界输入。原 benchmark 正式路径使用最终缩放=1；本验证覆盖缩放=0 和 1 两种。QEMU 只生成独立参考，不是 Vortex 性能数据来源。

SimX：9 个输入 × 2 方向 × 2 缩放，共 36 次 2048 点变换、147,456 个 INT16 分量全部与原版逐位相同。3 个 benchmark seed 每方向各测三次，周期中位数如下（`scale=1`、单次变换）：

| 模块 | 本地 tile 阶段 | 中间融合阶段 | 最终级与缩放 | 合计周期/变换 |
|---|---:|---:|---:|---:|
| DFT | 47,421 | 7,846 | 6,521 | 61,788 |
| IDFT | 47,421 | 7,846 | 6,521 | 61,788 |

RTLsim：使用 benchmark seed 20261022，两个方向、两个缩放的四次定点变换全部与原 RVV 逐位相同；缩放=1 的单次 DFT/IDFT 均为 62,531 周期。SimX 与 RTLsim 的周期属于各自设备模型，不是宿主机实测墙钟时间。

周期为每次 kernel 启动前后各核 MCYCLE 差值的最大值之和；不包括宿主传输、宿主准备及仿真器墙钟时间，不能直接宣称为 FPGA 实际微秒数。输入、输出与原 benchmark 工作量一致，不表示现有统一 `bench.py` 已接上 Vortex 后端。

浮点 FFT/IFFT：SimX 每种长度的三个不同输入（随机、单位冲激、常量），三个缩放模式和两个方向，共 42 批（126 次变换）与 NumPy 独立 FP64 参考一致，采用浮点误差容限而非定点逐位规则。快速随机输入测试的最大归一化误差小于 1.6e-7（基于各次的最大参考幅度）。

Bluestein：以原 Aerial 长度表为准，SimX 全部 53 种尺寸、正反两个方向，共 106 次变换均通过 FP64 独立参考核对，归一化最大误差 3.415e-7 以下（判定阈值 3e-6）。RTLsim 另测 12 点与 300 点两种尺寸、四次正反变换，归一化最大误差 2.734e-7 以下。其余尺寸的 RTLsim 未全量扫描。

| 时域 OFDM 规模 | 栅格 | 时域 IQ 样本 | TX 周期（含映射、IFFT、CP） | RX 周期（含去 CP、FFT、提取） | 往返最大绝对误差 |
|---|---|---:|---:|---:|---:|
| 2048 点、14 符号 | 106 RB | 30,720 | 1,293,781 | 1,224,004 | 5.62e-7 |
| 4096 点、14 符号 | 273 RB | 61,440 | 2,896,713 | 2,815,050 | 6.72e-7 |

RTLsim 快速回归同时验证 128/2048/4096 点浮点正反变换以及 4096 点、273 RB 的整时隙 OFDM；后者 TX 3,303,327 周期、RX 3,250,777 周期，往返最大绝对误差 5.63e-7 以下。最终包含 13 个阶段的构建又在 SimX 上通过快速定点、浮点及 OFDM 回归。

## 接入已移植 Aerial 链路（独立时域桥接测试）

`test_aerial_link.py` 直接调用已通过正确性验证的 Aerial 原生 Vortex 发送和接收 API，而非仅用随机构造的频域数据循环 FFT/IFFT。默认 273 RB / 30 kHz / MCS2 / QPSK / 1Tx 2Rx / 1层，BG2/Z352 四码块，13,576 bit TB。流程：

1. Vortex 完成 CRC、LDPC 编码、速率匹配、扰码、调制及栅格生成。
2. Vortex 执行 4096 点 IFFT，添加 352/288 点正常 CP，得到 61,440 个复数 IQ 样本（一时隙）。
3. CPU 对两个接收天线分别模拟确定性双径信道（无 AWGN；3/5 样本短延迟，均小于 CP），不执行 FFT。
4. Vortex 对两个接收波形移除 CP、执行 FFT 并提取 3276 个有效子载波；恢复栅格和独立解析信道频响比较。
5. Vortex 完成原有估计、均衡、软解调、速率恢复与 LDPC 解码。

结果：Fused 和 Separable 两种接收调用均 CRC=0、1697 字节全部恢复、TB错误数=0，两路频域恢复最大绝对误差分别为 5.20e-7、4.87e-7。发送侧 OFDM 2,906,501 周期，两个天线的接收 OFDM 分别 2,813,690 / 2,813,691 周期。原频域处理耗时单独记录在 JSON，不混入 FFT 计时。

通过 `/proc/self/maps` 验证此流程加载 Vortex runtime 而未加载 `libcuda.so` / `libcudart.so`。

## 重现

### Aerial 原生验证（推荐，不依赖 XSAI）

```bash
export AERIAL_SDK=$HOME/aerial-cuda-accelerated-ran
export VORTEX_FFT_ROOT=$HOME/vortex-fft-aerial-only
bash build.sh --aerial-only
bash run.sh --bluestein --size 600 # 50 RB，正向 DFT 与逆向 IDFT
bash run.sh --aerial-only --quick # FP32 FFT/IFFT 与 OFDM
# 可选：完整 53 种 Aerial DFT-s-OFDM 尺寸
bash run.sh --bluestein
```

上述构建不编译 XSAI RV64 参考程序、不运行 QEMU、不读取 Q15 测试资产。DFT-s-OFDM 长度来自官方 CUDA workspace 的 53 项列表；验证以官方 `5GModel/nr_matlab/util/bluestein_fft.m`、`bluestein_ifft.m` 和 `pxsch/detPusch.m` 的归一化约定为参考。设置 `AERIAL_REFERENCE_ENGINE=matlab` 或 `octave` 可直接执行原始 MATLAB 函数，默认 `auto` 在无引擎时使用独立 NumPy FP64 DFT/IDFT，日志记录具体引擎及源码哈希。参考不计入 Vortex 周期。误差判定为每次变换的最大绝对误差/参考最大幅度小于 `3e-6`（本移植验证阈值，并非宣称 NVIDIA 官方允差）。

### 旧 XSAI 兼容路线

在 WSL Ubuntu-22.04（Vortex SDK 编译工具在此前工作目录）运行：

```bash
cd $REPO_ROOT/aerial-vortex-fft
bash build.sh
bash run.sh
VORTEX_DRIVER=rtlsim bash run.sh --quick
bash run.sh --bluestein
VORTEX_DRIVER=rtlsim bash run.sh --bluestein --size 12 --size 300
bash run_aerial_link.sh
```

QEMU 要求支持 RVV 1.0；本机系统 QEMU 6.2 不支持，构建脚本会优先采用本次下载到工作目录的独立 QEMU 7.2，也可显式传 `QEMU_RISCV64=/path/to/qemu-riscv64`。程序和原始结果位于 `$HOME/vortex-fft-20261126/`。`evidence/` 中保留测试结果与源码校验清单。

## 边界

这是算法和计算后端移植；并非原 cuFFTDx/CUDA ABI 的二进制兼容实现。Bluestein 已提供可调用的原生 transform-precoding DFT/IDFT API，但当前 Aerial PUSCH 完整链路验证仍为普通 CP-OFDM（未开启 transform precoding）；尚需把 DFT-s-OFDM 的栅格、接收均衡和相应配置接入正式统一 API。普通 USRP 仍需要样本流与实时调度、同步等接口，尚无真实射频或 FPGA 实机验证。Q15 实现保持 K3 RVV 定点语义，不应与 Aerial FP32 数值或 x86 另一套定点实现混为同一逐位规范。

定点兼容实现依据原有 XSAI/OAI `oai_dfts_rvv.h`（OAI Public License 1.1）；浮点 radix-2 / Bluestein 内核以数学算法独立实现，原 Aerial 代码仅用于核对变换语义和输入长度。
