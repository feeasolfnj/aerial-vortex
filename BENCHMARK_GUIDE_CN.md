# CPU + Vortex：Aerial 移植版下载、测试与 Benchmark 操作手册

**适用对象：** 已经在自己的 Linux / WSL2 电脑中部署 Vortex SimX 或 RTLsim、
希望复现 Aerial 移植后的物理层计算、功能正确性及性能实验的同事。

**当前版本：** 2026-12-03（研究原型）。本手册优先介绍可以独立运行的编码实验，
随后介绍 PUSCH、FFT、MIMO 等模块及其前置条件。

## 目录

1. [先了解测试方式](#1-先了解测试方式)
2. [下载代码](#2-下载代码)
3. [检查 Vortex 环境](#3-检查-vortex-环境)
4. [运行第一个 LDPC Benchmark](#4-运行第一个-ldpc-benchmark)
5. [运行完整 DLSCH 编码 Benchmark](#5-运行完整-dlsch-编码-benchmark)
6. [与 XSAI Benchmark 的官方参考向量对齐](#6-与-xsai-benchmark-的官方参考向量对齐)
7. [其他物理层模块测试](#7-其他物理层模块测试)
8. [测试完整 PUSCH 链路](#8-测试完整-pusch-链路)
9. [如何读取和汇报 Benchmark 结果](#9-如何读取和汇报-benchmark-结果)
10. [常见问题](#10-常见问题)

## 1. 先了解测试方式

我们采用两个仓库协作，而不是将一个 CPU 可执行程序直接交给 Vortex：

| 仓库 | 作用 |
|---|---|
| [aerial-vortex](https://github.com/feeasolfnj/aerial-vortex) | 移植后的设备 Kernel、CPU host、Vortex Runtime 调用、SimX/RTLsim 构建脚本、分阶段计时和原生测试 |
| [xsai-module-benchmark](https://github.com/feeasolfnj/xsai-module-benchmark) | 跨架构参考向量、CPU Benchmark、统一参考输出比较器和官方 MATLAB 参考生成工具 |
| [NVIDIA Aerial](https://github.com/NVIDIA/aerial-cuda-accelerated-ran) | 原版 5G 算法和标准数据表、MATLAB 5GModel 等依赖 |
| [Vortex](https://github.com/vortexgpgpu/vortex) | RISC-V SIMT 设备编译工具链、模拟器和 Runtime |

```text
                     独立参考算法 / 已有官方参考向量
                                  |
CPU Host：生成输入、配置和调用 Runtime
                                  |
                 上传输入 + 加载 .vxbin + 提交任务
                                  |
           Vortex SimX（架构模拟）或 RTLsim（RTL 模拟）
                                  |
                     读取真实计算输出与设备周期
                                  |
                       参考答案比较 / PASS 或 FAIL
```

已移植的计算在 Vortex 中执行，CPU 负责控制、读写数据和结果比较。
不要求 NVIDIA GPU 执行这些内核。

**重要边界：** 当前 `xsai-module-benchmark/bench.py` 的 CPU 运行入口尚未
直接支持 `--backend vortex-simx` 或 `--backend vortex-rtlsim`。
Vortex 的实际执行入口在 `aerial-vortex` 中；两者可以通过共同的固定输入和独立参考
对齐。不要直接用 `bench.py run DL` 来声称已经运行了 Vortex。

## 2. 下载代码

以下命令均在 Linux Bash 或 Windows WSL2 中执行，而非原生 PowerShell。
如果是 Windows，可先在 PowerShell 中进入自己已安装的发行版，例如
`wsl -d Ubuntu-22.04`。

建议将两个团队仓库放在同一级目录：

```bash
mkdir -p "$HOME/airan-work"
cd "$HOME/airan-work"

git clone https://github.com/feeasolfnj/aerial-vortex.git
git clone https://github.com/feeasolfnj/xsai-module-benchmark.git

export PORT_REPO="$HOME/airan-work/aerial-vortex"
export XSAI_BENCHMARK="$HOME/airan-work/xsai-module-benchmark"
```

已有仓库可在确认自己的工作区无未提交修改后使用 `git pull --ff-only` 更新。
不要覆盖同事自己的开发分支。记录每次实际使用的代码版本：

```bash
git -C "$PORT_REPO" rev-parse --short HEAD
git -C "$XSAI_BENCHMARK" rev-parse --short HEAD
```

如果没有 Aerial 官方源码，需要另外下载。LDPC 内核测试仅需官方源码中的
稀疏校验矩阵，不需要编译 CUDA SDK。

```bash
git clone https://github.com/NVIDIA/aerial-cuda-accelerated-ran.git \
  "$HOME/aerial-cuda-accelerated-ran"
git -C "$HOME/aerial-cuda-accelerated-ran" checkout 4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c
```

如果已经拥有对应版本，直接设置路径即可，无需再次克隆。
某些官方资源由 Git LFS 管理；按上游说明为所选测试取得所需文件即可。

## 3. 检查 Vortex 环境

### 3.1 设置实际安装路径

以下默认路径与我们的实验布局一致；同事必须按照自己的安装位置修改。
不要把 Windows 上其他人的绝对路径照抄到自己的 Linux。

```bash
export VORTEX_ROOT="$HOME/vortex"
export VORTEX_TOOLS="$HOME/vortex-tools"
export AERIAL_SDK="$HOME/aerial-cuda-accelerated-ran"

# 保留前面定义的团队仓库路径
export PORT_REPO="$HOME/airan-work/aerial-vortex"
export XSAI_BENCHMARK="$HOME/airan-work/xsai-module-benchmark"
```

我们验证过的版本：

| 组件 | 参考版本 |
|---|---|
| Linux 宿主环境 | Ubuntu 22.04 / WSL2（x86-64） |
| NVIDIA Aerial | 4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c |
| Vortex v3.0 | 7fe19369587c087f902c3e2bc2add612aa910a95 |
| Vortex 预编译工具链 | v3.0.1、RV32 |

其他版本可能存在 Vortex API 或配置差异，需单独验证，不能默认二进制兼容。
本项目要求编译后的 Vortex 原生 Runtime 和设备工具链，而不只是已经克隆源码。
预期 Vortex 构建位于 `$VORTEX_ROOT/build`。

```bash
git -C "$VORTEX_ROOT" rev-parse --short HEAD
git -C "$AERIAL_SDK" rev-parse --short HEAD

test -x "$VORTEX_TOOLS/llvm-vortex/bin/clang++" && echo "LLVM OK"
test -f "$VORTEX_ROOT/build/sw/kernel/libvortex2.a" && echo "Kernel library OK"
test -f "$VORTEX_ROOT/build/sw/runtime/libvortex.so" && echo "Runtime OK"
test -f "$VORTEX_ROOT/build/sw/runtime/libvortex-simx.so" && echo "SimX OK"
test -f "$VORTEX_ROOT/build/sw/runtime/libvortex-rtlsim.so" && echo "RTLsim OK"
test -f "$AERIAL_SDK/cuPHY/src/cuphy/error_correction/nrLDPC.cuh" && echo "Aerial sparse graph OK"
```

需要的工具链目录包括 `llvm-vortex`、`riscv32-gnu-toolchain`、`libc32`、
`libcrt32`；RTLsim 还需要对应的 RTL 模拟器构建。
没有相应文件时请按照
[Vortex 固定版本 README](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/README.md)
完成构建，而不是复制不配套的运行库。

### 3.2 Python 依赖

原生 LDPC 单内核参考生成只需要 Python 标准库；完整编码、PUSCH 等还需要
NumPy、h5py。推荐使用一个独立虚拟环境：

```bash
python3 -m venv "$HOME/aerial-vortex-python"
source "$HOME/aerial-vortex-python/bin/activate"
python3 -m pip install numpy h5py
python3 -c 'import numpy, h5py; print("Python dependencies OK")'
```

如果系统没有 venv 模块，需要先通过发行版包管理器安装。
本机旧脚本保留了此前的 Python 依赖目录作为兼容路径；在自己的 venv 中安装依赖即可。

### 3.3 配置模拟器拓扑

Vortex 的硬件线程容量由核数、每核 Warp 数、每 Warp 线程数决定，
它不等于宿主电脑的 CPU 数，也不代表每周期所有硬件线程一定同时发射指令。

为了从相同基线开始，建议先使用单 cluster、1 核、4 Warp/核、4 线程/Warp：

| 测试 | 核数 | Warp/核 | 线程/Warp | Block 线程数 |
|---|---:|---:|---:|---:|
| 原生 LDPC / 完整编码基本测试 | 1 | 4 | 4 | 16 |
| 后续 PUSCH、测量、FFT、MIMO 代表配置 | 2 | 4 | 32 | 128（部分测试） |

在固定版本的 `VX_config.toml` 中，相关字段为
`VX_CFG_NUM_CORES`、`VX_CFG_NUM_WARPS`、`VX_CFG_NUM_THREADS`。
修改配置后，按照 Vortex 官方构建流程重新生成配置和对应 Simulator/Runtime。
记录实际启动输出中的配置。不要只改测试命令的数字而继续使用旧拓扑的库。
建议保留原本已验证的构建并另建所需配置，而不是覆盖现有实验。

后续支持 `VORTEX_RUNTIME` 的脚本可以用该变量指定同拓扑的运行库目录。
早期符号处理、译码和前端脚本按以下固定目录查找拓扑运行库：

```text
$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime/
```

该目录名称只是历史实验约定，目录必须实际包含 2/4/32 版本的
`libvortex.so`、`libvortex-simx.so` 等配套运行库（RTLsim 还需要 RTLsim 库）。
如果需要多拓扑实验，按各目录 README 准备多个独立运行库。

## 4. 运行第一个 LDPC Benchmark

### 4.1 使用 SimX

```bash
cd "$PORT_REPO"
bash aerial-ldpc/run_native.sh simx 1 8 0 16
```

### 4.2 使用 RTLsim

```bash
bash aerial-ldpc/run_native.sh rtlsim 1 8 0 16
```

参数含义：

| 参数 | 含义 |
|---|---|
| simx / rtlsim | 选择设备模拟器 |
| 1 | 执行的 LDPC 码块数量 |
| 8 | 起始测试向量偏移 |
| 0 | 不跳过最前两个打孔列，输出完整码字 |
| 16 | 每个线程块包含的逻辑线程数 |

注意这里的 `1` 是码块数量，不是 Vortex 核数。
该脚本使用 `$VORTEX_ROOT/build/sw/runtime` 的实际配置。
首次执行时会读取官方 Aerial 校验矩阵，独立生成输入和 GF(2) 参考，
再用 LLVM 编译 `ldpc_port.cpp`，启动 Vortex 设备内核。

典型结果（我们原先的 1 核、4 Warp、4 线程/Warp 数据）：

```text
DEVICE=Vortex native BG1 Zc224 ... threads_per_block=16 lmem_bytes=1904
PERF: instrs=35152, cycles=102454, IPC=0.343
RESULT ... compared_bits=15232 word_errors=0 syndrome_violations=0 ...
PASSED!
```

SimX 示例为 102454 个模型周期、RTLsim 102374 个周期。
这是一个 LDPC **码块**，不是完整 TB 编码性能；不同拓扑下周期会变化。

检查所有 17 个独立参考输入，或者输出打孔后码字：

```bash
bash aerial-ldpc/run_native.sh simx 17 0 0 16
bash aerial-ldpc/run_native.sh simx 17 0 1 16
```

默认输出目录为 `$HOME/vortex-aerial-ldpc-20261125`，含实际生成的
`native.vxbin`、参考数据及日志。`AERIAL_LDPC_OUT` 可以为单内核测试指定
单独目录，但后续完整编码当前依赖默认目录，因此第一次完整编码请保留默认布局。

## 5. 运行完整 DLSCH 编码 Benchmark

这是与我们 CPU Benchmark 中 DL/DLSCH encoding 更接近的工作量：

| 参数 | 数值 |
|---|---|
| MCS、分配 RB | MCS9、50 RB |
| 基图 / 提升参数 | BG1 / Zc224 |
| 码块数 | 2 CB/TB |
| 输入 TB | 9480 bit（1185 字节） |
| 输出 | 14400 bit（1800 字节，速率匹配和交织后、未加扰调制） |
| 调制 / RV | QPSK / RV0 |

首先完成第 4 节默认配置的原生 LDPC 测试；然后在 1/4/4 拓扑下运行：

```bash
cd "$PORT_REPO"
bash aerial-ldpc/full/run_full.sh simx seed20261022 packed
bash aerial-ldpc/full/run_full.sh rtlsim seed20261022 packed
```

`packed` 是打包位运算优化版，`bitwise` 是逐比特速率匹配对照版。
`fixtures/` 已包含合成的 HDF5 输入和正确答案，以及对应 SHA-256 元数据。
首次运行将转换这些文件并生成各阶段设备程序，不需要另外找个人电脑文件。

测试包含：

| 阶段 | 功能 |
|---|---|
| input preparation | 输入格式转换 |
| TB CRC | TB CRC24A |
| segmentation | 分段、CB CRC24B、填充 |
| LDPC | 计算校验比特 |
| rate matching | 速率匹配、交织、输出打包 |

输出中每个 `STAGE` 有真实设备执行的周期、指令数和错误比特数。
最终应有：

```text
VERIFY rate_selection_bit_errors=0 final_bit_errors=0
PASSED! total_bit_errors=0
```

也可以进行正向和故意错误的参考答案测试：

```bash
bash aerial-ldpc/full/run_all.sh packed
```

它依次运行两种模拟器、三个正常输入和一个被故意改错的参考。
该负向用例必须明确失败，整套回归才算成功；不要把预期的负向 FAIL
误认为编码器发生随机错误。

默认日志目录：`$HOME/vortex-aerial-full-20261125`。
例如 `simx-seed20261022-packed.log`。

## 6. 与 XSAI Benchmark 的官方参考向量对齐

这里有两种方式。第一种适合只想运行 Benchmark 的同事；第二种适合需要
严格复现官方模型各阶段结果或者开发新设备适配器的同事。

### 6.1 使用预生成参考，无需 MATLAB/Octave

团队 CPU Benchmark 仓库已经包含 Aerial 原版 MATLAB 函数计算出来的
官方模型 JSON：

```bash
export DL_REF="$XSAI_BENCHMARK/examples/reference-dl-aerial-z224-seed20261022.json"
export FULL_OUT="$HOME/vortex-aerial-full-20261125"
```

先完成第 5 节真实 Vortex 执行，再核对原生测试夹具的最终参考
与团队 CPU Benchmark 的官方参考完全一致：

```bash
python3 "$XSAI_BENCHMARK/reference_vectors.py" check \
  "$DL_REF" "$FULL_OUT/seed20261022/final.bin"
```

预期：

```json
{
  "status": "passed",
  "expected_bytes": 1800,
  "actual_bytes": 1800,
  "compared_bits": 14400,
  "bit_errors": 0
}
```

这里的 `final.bin` 是 Vortex 测试夹具的**参考值**，不是设备实际输出文件。
此命令验证两份参考的最终编码数据一致；真正的 Vortex 实际输出核验由
第 5 节的 `full_host` 完成，它逐阶段读取设备实际缓冲并计算误差。
必须两项均 PASS，不能只比较两个参考文件就声称已测试设备。

对于已完成映射的数据格式，通用接口也能提取输入和参考：

```bash
REF_DIR=$(mktemp -d)
python3 "$XSAI_BENCHMARK/reference_vectors.py" extract \
  "$DL_REF" "$REF_DIR/vector"
# 由自己的设备适配器读取 input.bin，真实执行并导出 actual.bin 后再检查：
if [ -f "$REF_DIR/vector/actual.bin" ]; then
  python3 "$XSAI_BENCHMARK/reference_vectors.py" check \
    "$DL_REF" "$REF_DIR/vector/actual.bin"
fi
```

当前 Vortex 完整编码程序直接在内存中完成比对，并不会由以上提取命令
自动产生 `actual.bin`。独立设备适配器必须真实导出输出；严禁把
`expected.bin` 复制成 `actual.bin` 作为所谓验证结果。

### 6.2 直接使用 Aerial 官方 MATLAB 模型的各阶段答案（可选）

如果需要重新生成参考数据，请先确保已安装 GNU Octave（含
`octave-cli`）或 MATLAB，并使用未修改的 Aerial 官方源码及数据表。
执行以下示例前请先按第 5 节生成 Vortex CRC 表和设备二进制。

```bash
cd "$XSAI_BENCHMARK"
export FULL_OUT="$HOME/vortex-aerial-full-20261125"
OFFICIAL_TMP=$(mktemp -d)

python3 generate_aerial_matlab_reference.py \
  --aerial-root "$AERIAL_SDK" \
  --engine-kind octave \
  --input-vector examples/reference-dl-z224-seed20261022.json \
  --work-dir "$OFFICIAL_TMP/stages" \
  --output "$OFFICIAL_TMP/official.json"

python3 export_aerial_vortex_reference.py \
  --vector "$OFFICIAL_TMP/official.json" \
  --stages "$OFFICIAL_TMP/stages" \
  --out "$OFFICIAL_TMP/vortex-input" \
  --crc-table "$FULL_OUT/crc_tables.bin"
```

若使用 MATLAB，将 `--engine-kind octave` 改为 `--engine-kind matlab`。
上面只调用官方计算函数生成答案，不执行 CUDA。

再使用同一个固定的 1 核 / 4 Warp / 4 线程配置分别执行：

```bash
export LD_LIBRARY_PATH="$VORTEX_ROOT/build/sw/runtime:$VORTEX_TOOLS/llvm-vortex/lib"

VORTEX_DRIVER=simx "$FULL_OUT/full_host" "$OFFICIAL_TMP/vortex-input" \
  seed20261022 packed 1 4 4 1 16 "$FULL_OUT"

VORTEX_DRIVER=rtlsim "$FULL_OUT/full_host" "$OFFICIAL_TMP/vortex-input" \
  seed20261022 packed 1 4 4 1 16 "$FULL_OUT"
```

末尾数字依次是 **核数、每核 Warp 数、每 Warp 线程数、TB 批量、
Block 线程数**。两条命令应均报告 14400 个最终比特完全一致。
这种方式每个阶段的参考结果都源于官方模型，亦已在我们先前实验验证。

### 6.3 对其他架构的通用入口

团队 CPU Benchmark 中八项传统指标具有独立参考，包括 DL、UL、DFT、IDFT、
信道估计、信道测量、符号处理及 LLR。
可参考
[跨架构正确性验证说明](https://github.com/feeasolfnj/xsai-module-benchmark/blob/main/MODULE_REFERENCE_SUITE.md)。

目前只有编码已经实际验证了与这里同口径的官方参考互通。其余 Vortex
模块已有各自测试与独立参考，但还需要将数据精度、负载、输出布局统一之后，
才能使用同一份 XSAI 定点参考；不能把不同算法的结果直接做逐比特比较。
神经网络插件不在本手册当前统一验证范围。

## 7. 其他物理层模块测试

### 7.1 先准备附加依赖

以下模块代表性测试主要使用 2 核、4 Warp/核、32 线程/Warp 的运行库。
需要实际构建这种拓扑并将配套 Runtime 指定给支持该环境变量的脚本：

```bash
# 将路径改为自己的已构建 2/4/32 Runtime 目录
export VORTEX_RUNTIME="$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime"
test -f "$VORTEX_RUNTIME/libvortex.so"
test -f "$VORTEX_RUNTIME/libvortex-simx.so"
```

对符号处理、接收前端、早期译码脚本，仍需按第 3.3 节准备其固定目录约定。

符号处理和 notebook 依赖 Aerial 官方生成的 Gold 序列查找表：

```text
$AERIAL_SDK/build-pyaerial-x86/cuPHY/src/cuphy/LUTS/GOLD_1_SEQ_LUT.h
$AERIAL_SDK/build-pyaerial-x86/cuPHY/src/cuphy/LUTS/GOLD_2_32_P_LUT.h
$AERIAL_SDK/testVectors/cuPhyChEstCoeffs.h5
```

这些文件是标准数学数据，不是 NVIDIA GPU 计算结果。若官方 SDK 已按
上游指南在该构建目录配置完成，可构建官方 `CRCLUTGEN` 目标生成 LUT，
或使用同一 Aerial 源码版本产生的团队共享文件。需要 CMake 配置及其
依赖，但并不要求运行 CUDA 内核；不要用未知版本或未经核对的文件替代。
滤波系数来自官方仓库，按上游 Git LFS 指引取得实际文件（非 LFS 文本指针）。

### 7.2 符号处理、译码和信道估计

```bash
cd "$PORT_REPO"

# PUSCH symbol processing：均衡、LLR、解扰
bash aerial-pusch-symbol/run.sh simx seed20261022 2 4 32 1 128

# ULSCH decoding：公开固定 Z224 参考、速率恢复/译码/CRC
bash aerial-pusch-decoder/run.sh simx z224 2 4 32 128

# PUSCH frontend：信道估计、噪声估计并接入接收链路
bash aerial-pusch-frontend/run.sh simx link50-front-flat 2 4 32 128
```

将首个参数改为 `rtlsim` 可选择相应 RTLsim 运行库（先准备 SimX 所需
依赖资产）。详细工作量及依赖见
[符号处理](aerial-pusch-symbol/README.md)、
[译码](aerial-pusch-decoder/README.md)、
[信道估计/前端](aerial-pusch-frontend/README.md)。

早期符号处理配置为 50 RB / 16-QAM / 1Rx / 1Layer，
并不代表所有 Aerial 调制和天线配置。

### 7.3 信道测量与 DFT/IDFT

针对 Aerial 的性能测试与功能核对，选择原生浮点模式，不需要 XSAI、OAI 的 AVX2 参考库或 QEMU。使用官方 Aerial SDK 中 `5GModel/nr_matlab/shared/measureRssi.m`、`util/bluestein_fft.m` 和 `util/bluestein_ifft.m` 的验证路线。若安装 MATLAB 或 Octave，可直接运行这些未修改的上游模型；否则使用独立 FP64 数学参考，日志明确标记实际引擎。

```bash
export AERIAL_SDK="$HOME/airan-work/aerial-cuda-accelerated-ran" # 改为官方 SDK 的实际路径
export VORTEX_MEAS_ROOT="$HOME/vortex-aerial-measurement"
export VORTEX_FFT_ROOT="$HOME/vortex-aerial-fft"
# 要求直接执行官方 MATLAB 模型时，明确设置已安装的引擎：
# export AERIAL_REFERENCE_ENGINE=octave # 或 matlab
cd "$PORT_REPO/aerial-vortex-measurement"
bash build.sh --aerial-only
bash run.sh --aerial-only --quick
cd "$PORT_REPO/aerial-vortex-fft"
bash build.sh --aerial-only
bash run.sh --bluestein --size 600 # 50 RB，DFT 和 IDFT
```

将 `VORTEX_DRIVER=rtlsim` 放在运行命令前可选择 RTLsim。`bash run.sh --aerial-only --quick`（FFT 目录）测试 FP32 FFT/IFFT 和时域 OFDM；`bash run.sh --bluestein` 测试官方 53 种长度。注意：这些是 Aerial 原生浮点测量与变换，不能与旧 XSAI INT16 2048 点逐位对照视为完全相同的工作量。

见 [信道测量](aerial-vortex-measurement/README.md)、
[DFT/IDFT/FFT](aerial-vortex-fft/README.md)。
旧定点兼容测试仍保留，只有主动选择旧路线时才需要 XSAI。

### 7.4 其他模块入口

更复杂的 MIMO、UCI、参考信号和控制信道测试请先完成各目录 README 所列构建。

| 模块 | 详细操作 |
|---|---|
| MIMO / MU-MIMO | [aerial-vortex-mimo](aerial-vortex-mimo/README.md) |
| PUSCH UCI、CSI2 | [aerial-vortex-pusch-uci](aerial-vortex-pusch-uci/README.md) |
| SRS、CSI-RS | [aerial-vortex-reference-signals](aerial-vortex-reference-signals/README.md) |
| PRACH、PUCCH、Polar、PDCCH、SSB | [aerial-vortex-control](aerial-vortex-control/README.md) |
| cuPHY API 子集 | [aerial-vortex-cuphy](aerial-vortex-cuphy/README.md) |

这些是独立后端或有限的完整信道测试，不是统一的全 SDK CUDA 替换。

## 8. 测试完整 PUSCH 链路

使用官方 Aerial PUSCH notebook 的有限适配版本。满足第 7.1 节的
Gold LUT、滤波系数及 2/4/32 运行库要求之后：

```bash
cd "$PORT_REPO/aerial-vortex-official-notebook"

# 第一轮建议先测 50 RB
bash build.sh 50 2
VORTEX_RB=50 VORTEX_MCS=2 bash run.sh --preflight-only
VORTEX_RB=50 VORTEX_MCS=2 VORTEX_CP_POLL_TIMEOUT_S=90 \
  bash run.sh --snr 0 20 --slots 1

# 再测试 Aerial 官方默认 273 RB 配置
bash build.sh 273 2
VORTEX_RB=273 VORTEX_MCS=2 bash run.sh --preflight-only
VORTEX_RB=273 VORTEX_MCS=2 VORTEX_CP_POLL_TIMEOUT_S=90 \
  bash run.sh --snr 0 20 --slots 1
```

当前这个 notebook 脚本固定使用 SimX。不要仅设置 RTLsim 环境变量就声称
运行了该 notebook 的 RTLsim 版本；其他独立 RTLsim 完整 TB 工况见模块文档。

预期预检查输出：

```text
PREFLIGHT_TX full code and grid match ...
PREFLIGHT_RX Fused payload and CRC match
PREFLIGHT_RX Separable payload and CRC match
VORTEX_PROFILE_PREFLIGHT_PASSED!
```

完整短测可观察 TB/CRC 及链路结果。少量 slot 仅用于 smoke test，不应
将一次成功写成统计意义上的 BLER 曲线或实时基站验证。

默认输出：`$HOME/vortex-official-notebook-20261125/profiles/`。
见 [官方 notebook 移植说明](aerial-vortex-official-notebook/README.md)。

## 9. 如何读取和汇报 Benchmark 结果

### 9.1 正确性

完整编码结果必须满足：

- 输入、输出及配置正确。
- 14400 个最终编码比特全部一致。
- `final_bit_errors=0`、`total_bit_errors=0`。
- 对于有校验方程检查的 LDPC 内核，`syndrome_violations=0`。

数学上，0 个错误才是 PASS，出现 1 个及以上错误即 FAIL。
浮点信道处理、FFT 等使用各模块自己的数值容差，而非简单套用编码的逐比特规则。

### 9.2 性能

| 输出字段 | 含义 |
|---|---|
| STAGE cycles | 当前设备阶段的模型周期 |
| instrs | 模型支持的指令退休计数 |
| PROFILE_TOTAL cycles | 各分步骤测量周期之和 |
| PIPELINE mode=resident | 数据驻留设备时的完整流水线模型周期 |
| host_launch_sync_ms / host_wall_ms | 宿主 CPU 执行软件模拟所花的真实墙钟时间 |
| bit_errors / final_bit_errors | 对参考的计算误差 |

手册配套复测（2026-12-03，1 核、4 Warp、4 线程/Warp、单 TB、16 线程/Block、
seed20261022、packed）得到以下数字。不同版本、配置和输入不要直接与之混比：

| 编码阶段 | SimX 模型周期 | RTLsim 模型周期 |
|---|---:|---:|
| 输入格式转换 | 17,466 | 17,426 |
| TB CRC | 32,833 | 32,632 |
| 分段、CB CRC、填充 | 38,441 | 38,345 |
| LDPC | 204,127 | 204,009 |
| 速率匹配、交织、打包 | 21,219 | 21,138 |
| 分步骤测量之和 | 314,086 | 313,550 |
| 驻留流水线 | 313,980 | 313,546 |
| 最终错误比特数 | 0 | 0 |

SimX/RTLsim 的模型周期和宿机计时不能混为一谈。只有在明确假设目标设备频率
时才能将周期换算成假设延迟：

\[
t_{\mu s}=\frac{C}{f_{\mathrm{MHz}}}
\]

例如 54912 个模型周期，若假设 2.2 GHz（2200 MHz），则理想换算值为
24.96 µs。这不是实际测得的 FPGA 耗时；模拟器没有被物理锁频到 2.2 GHz。
批量 N 个 TB 的摊销周期是整批周期除以 N，不能与单任务延迟混淆。

多核拓扑和批量扫描另见 [编码 Sweep 说明](aerial-ldpc/full/SWEEP.md)；
配套 Runtime 与线程块配置必须先全部准备好。比较 K3、DGX Spark 与
Vortex 时应统一真实工作量、参考、阶段范围、是否包含数据传输以及并行配置。

建议同事回传如下信息（不要只发送一张总耗时截图）：

| 项目 | 实验记录 |
|---|---|
| 宿主系统 / 主要 CPU | |
| Aerial / Vortex / LLVM 版本 | |
| aerial-vortex / xsai-module-benchmark 提交 | |
| SimX 或 RTLsim | |
| cluster / core / Warp / thread / Block | |
| RB / MCS / BG / Zc / TB/CB 数量 | |
| 测试输入与参考 SHA-256 | |
| 各步骤周期、整批周期 / 每 TB 周期 | |
| 错误比特数、CRC、PASS/FAIL | |
| 模拟器墙钟时间（独立记录） | |
| 原始测试日志路径 | |

### 9.1 MPM 性能分析与 XSAI 条件对齐

新增 [物理层性能分析与对齐测试手册](validation/phy_mpm/README_CN.md)，
涵盖八项传统 PHY 指标以及额外负载、原生/兼容实现对照，包含可配置的
环境路径、完整运行命令和指标解释。准备匹配的 2 核、4 Warp、32 线程
SimX runtime 及各模块资产后，可从仓库根目录运行：

```bash
python3 validation/phy_mpm/run_aligned.py prepare
python3 validation/phy_mpm/run_aligned.py all
```

[12-07 周期及 MPM 结果](validation/phy_mpm/evidence/20261207/summary.md)
记录每个模块真实条件、原生与兼容路径及仍未严格等同的边界。
更多正确性证据见 [官方模型与 BER/BLER 扩展验证](validation/paired_pusch/evidence-20261204/AERIAL_VORTEX_ACCURACY_REPORT_CN.md)。

## 10. 常见问题

| 问题 | 排查方法 |
|---|---|
| 找不到 `clang++` | 检查 `VORTEX_TOOLS/llvm-vortex/bin` 与固定版工具链 |
| 找不到 `libvortex2.a` 或 Runtime | 完成 Vortex 的 RV32 构建，检查 `build/sw` |
| SimX 成功、RTLsim 无法加载 | 检查 RTLsim 驱动及其配套运行库和 Verilator 构建 |
| `Unexpected simulator configuration` | 实际运行库拓扑与命令数字不一致；用匹配库，不要只修改参数 |
| 找不到 `nrLDPC.cuh` | 设置正确的 `AERIAL_SDK` |
| 找不到 HDF5 旁的 JSON 或校验失败 | 更新移植仓库，检查 `fixtures/` 中相同 seed 的 HDF5/JSON 均存在；不要绕过哈希校验 |
| `ModuleNotFoundError: h5py` | 激活自己的 Python venv 并安装 NumPy/h5py |
| PUSCH 找不到 Gold LUT 或系数 | 按第 7.1 节准备对应版本的官方数学资产 |
| `bench.py` 不认识 Vortex 后端 | 当前需要通过本仓库 Vortex 执行程序与 Benchmark 参考工具协同测试 |
| RTLsim 很慢 | 先看模型周期和正确性；软件仿真实际用时较长是正常现象 |

如仍有问题，需要将完整命令、实际版本/拓扑、报错末尾以及对应日志发给维护者，
无需提供个人账号密码或机器私有路径。

其他详细资料：[上游与环境说明](REPRODUCIBILITY.md)、
[模块移植状态](MIGRATION_STATUS.md)、
[发布验证结果](RELEASE_VALIDATION.md)。
