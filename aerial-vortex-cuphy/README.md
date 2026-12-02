# Aerial cuPHY Vortex 后端：PUSCH / PDSCH 原生接口与 Python 上层适配

日期：2026-11-25。Aerial 本机版本 `4f65f97`，Vortex v3.0 `7fe1936`。

## 已完成

独立动态库 `libcuphy_vortex.so` 使用本机 Aerial **原版** `cuphy_api.h` 和 `cuphy.h` 编译，导出以下同名同原型 API：

- `cuphyCreatePuschRx`
- `cuphySetupPuschRx`（phase 1 / phase 2）
- `cuphyRunPuschRx`（处理、复制或两者合并）
- `cuphyDestroyPuschRx`
- `cuphyCreatePdschTx`、`cuphySetupPdschTx`、`cuphyRunPdschTx`、`cuphyDestroyPdschTx`
- `cuphyCreateTensorDescriptor`、`cuphySetTensorDescriptor`、`cuphyGetTensorDescriptor`、`cuphyGetTensorSizeInBytes`、`cuphyDestroyTensorDescriptor`
- `cuphyGetErrorName` 和 `cuphyGetErrorString`

附加 `cuphyVortexGetPuschStats` 和 `cuphyVortexGetPdschStats` 用于设备模拟周期及各阶段诊断；不是原版 Aerial API。

库在 Create 时打开 Vortex device/queue、加载13个实际 Vortex kernel 模块、分配持久设备缓冲区；Setup 验证原生 UE/Cell/DMRS 配置，计算输出布局并绑定 IQ 与输出内存；Run 时上传调用者提供的频域 IQ，通过设备缓冲区依次执行 DMRS、LS/WFreq4 信道估计、噪声估计、均衡、LLR、解扰、速率恢复、LDPC 和 CRC；Copy 读回 TB、CRC、可选信道估计和噪声方差。Destroy 释放 Vortex 资源。库不读取任何测试输入参考输出，只加载稀疏 BG1 表、Gold LUT、设备二进制，接收调用者提供的官方频域滤波系数及 IQ。

原版头文件中 CUDA 类型需要 SDK 头；已从现有本地 Aerial 容器提取这些头文件用于 ABI 编译（没有挂载 GPU），但动态库只链接 `libvortex.so`、标准 C/C++/数学库。`readelf` 无 `libcuda` 或 `libcudart` 依赖；在实际 SimX 进程的 `/proc/<PID>/maps` 中观察到 `libvortex.so` 和 `libvortex-simx.so`，无 NVIDIA CUDA 运行库。没有实现或伪装 CUDA 动态库。

## 当前明确的支持边界

这不是完整 `libcuphy.so` 的原样替换，也不代表未修改的 cuPHY 原生示例、pyAerial 或 cuPHY-CP 已支持 Vortex。它是一个严格拒绝未支持配置的 PUSCH/PDSCH API 子集。

| 项目 | 支持范围 |
|---|---|
| PUSCH | 单 cell / 单 UE / 单 layer / 单 Rx，106 RB carrier、50 RB allocation、MCS14/table0、16QAM、BG1/Z352、单TB 1857 B、两个CB、RV0 |
| PDSCH | 同样固定 106/50 RB、MCS14、16QAM、Z352、单端口单码字、RV0；13个连续符号、3个DMRS符号，支持动态 slot/DMRS ID/RNTI/beta 及 FP16/FP32 host 输出槽 |
| DMRS | type1 port0、CDM1、DMRS位置 0/5/10、静态信道、30 kHz 数字参数 |
| 输入 | 连续 host-addressable `CUPHY_C_16F` tensor `(1272,14,1)`，不是 CUDA GPU 地址 |
| 运行模式 | 同步 host API，`cudaStream_t=nullptr`，支持处理与复制分离；不支持 CUDA Graph、sub-slot、早期HARQ或重传 |
| 信道估计 | 既有 legacy WFreq4 + 静态 LS 时间平均，输出可选一个600复数估计平面 |
| 译码 | FP32 normalized-min-sum、最大12次迭代、早停；不是 CUDA FP16 decoder 的逐位对应实现 |
| 输出 | TB payload、CB/TB CRC、输出尺寸与偏移；可选 pre-EQ noise dB / 静态H |
| 其他 | MIMO、UCI、CFO/TO、RIC/实时、7.2e、原生CUDA分配和流、图调度、LBRM限制及PDCCH/PUCCH/PRACH/SRS等信道，均未适配 |

不支持的配置返回 `CUPHY_STATUS_UNSUPPORTED_CONFIG` 或 `CUPHY_STATUS_NOT_SUPPORTED`，不静默回退到 CPU 或 NVIDIA GPU。调用者必须提供合法大小的 host 缓冲区，当前版不支持并发访问同一句柄。

## 正确性验证

`api_smoke.cpp` 是独立调用程序，使用原版 cuPHY API 类型构造静态和动态参数。并非运行未修改的原版上层程序。它在同一句柄上连续两次接收，并检查 payload 及CRC；第二次使用原版 full-slot-proc / full-slot-copy 分开调用，验证输出在复制前未写回。额外用错误 RNTI 检查真正的接收解扰和译码，而不是从参考文件返回答案。

SimX 最终版和 RTLsim 正向测试：

| 工况 | payload错误字节数 | TB CRC | 迭代 | 周期 |
|---|---:|---|---|---:|
| 平坦无噪声 | 0 | 0 | 1/1 | 2,971,063 |
| 两径+18 dB AWGN | 0 | 0 | 2/2 | 4,706,278 |
| 错误 RNTI 负向 | 1,846（预期错误） | 0x9e1991（预期非零） | 2/2 | 4,802,129 |
| RTLsim 平坦无噪声 | 0 | 0 | 1/1 | 3,026,646 |

同工况 RTLsim 相比 SimX 周期增加 1.87%，两种后端均 `API_PASSED!`。最终版新增失败的配置不保留先前有效状态测试，确认失败后调用 Run 会返回 INVALID_ARGUMENT。`evidence/` 保存两种后端完整日志和依赖审计。

周期是13个设备阶段的各核最大 MPM 增量之和，不含 CPU input/output、setup、仿真宿主机时间；不是实际 FPGA 时间。负向配置51 RB、非法setup顺序、sub-slot会被明确拒绝。

## PDSCH 原生接口复测

发射侧和接收侧复用同一 `Context` / `Buffer` / `Kernel` 设备执行基础设施。PDSCH Create 分配持久缓冲区，Setup 解析原版 PDSCH cell/UE/CW/DMRS 配置，Run 执行已验证的 Z352 编码（TB/CB CRC、LDPC、速率匹配交织）、Gold 加扰、PDSCH DMRS 与调制映射，返回频域复数槽；目标资源之外保留调用者已有值。FP16 输出显式 RNE 量化，FP32 输出采用 Aerial 星座常量。代码对 13 symbol、3 DMRS、50 RB、1 layer 的固定参数范围进行检查。

独立参考使用 Aerial BG1 表、GF(2) 编码与独立 Gold 递推，两个不同 payload、slot、DMRS ID、scid、RNTI、符号位置、幅度系数；在两个模拟器上分别逐项核对 35,616 实部/虚部值（整个14×1272槽），7,800分配RE（900导频RE）及未分配区域。全部差错为0。不存在原版 CUDA 数值逐位比较的声明。

| 设备阶段 | SimX FP32 | RTLsim FP32 | SimX FP16 | RTLsim FP16 |
|---|---:|---:|---:|---:|
| TB CRC及输入打包 | 11,921 | 12,022 | 12,032 | 11,966 |
| CB分段及CRC | 9,791 | 9,721 | 9,830 | 9,737 |
| LDPC编码 | 44,810 | 45,013 | 44,810 | 45,153 |
| 速率匹配与交织 | 14,493 | 16,386 | 14,493 | 16,386 |
| Gold数据加扰 | 18,601 | 18,615 | 18,601 | 18,615 |
| DMRS生成 | 17,122 | 17,078 | 17,220 | 17,167 |
| 调制及资源映射 | 62,953 | 62,857 | 91,303 | 91,099 |
| **合计周期** | **179,691** | **181,692** | **208,289** | **210,123** |

测试还拒绝未Setup就Run、51RB、失效后的Run和CUDA Graph模式。FP16/FP32两栏采用不同payload、slot、幅度等配置，不能把周期差全部归因于FP16转换。新增 PDSCH 后，PUSCH 无噪声回归仍 2,971,063 周期且 CRC/数据精确一致。

## Python 上层适配

`portable_io.hpp` 提供双方共用的 host TensorView/HostTensor 和同步提交层，原生 device queue/event 位于Vortex后端内部，不伪造CUDA stream/event。`python_bridge.cpp` 将简单配置转换为原版 cuPHY 参数结构后调用同名API；`aerial_vortex.py` 提供限定工况的 `PdschTx.run()` 和 `PuschRx.run()` 原版风格参数、`__call__` 配置对象方式。

`aerial_backend.py` 是应用侧显式选择器：设置 `AERIAL_BACKEND=vortex` 后只导入Vortex实现，设置 `cuda` 则延迟导入原版pyAerial（本次没有运行CUDA）。现有上层应用需要修改导入入口为 `from aerial_backend import PdschTx, PuschRx`，且使用 host NumPy 数组，原版 CUDA 数组、完整配置默认值、HARQ、TensorRT 等尚未迁移。当前适配并非未修改的 pyAerial 软件整包替换。

最终 `run_python.sh` 以 Vortex 选择器运行并退出0。两组独立PDSCH输入（显式参数/原版风格配置对象）及两组PUSCH输入分别通过，Python输出为原版风格 host complex64 Fortran序 `(1272,14,1)` 栅格、和 `(TB CRC array, TB list)`。进程未导入CUDA、CuPy、TensorFlow或Torch，实际加载 `libvortex.so` / `libvortex-simx.so`，无 CUDA runtime。以下是 Python 通过原生API取得的阶段合计周期：

| 测试 | 周期 | 结果 |
|---|---:|---|
| PdschTx.run 第一组（FP16槽转complex64） | 205,081 | 输出错误0 |
| PdschTx.__call__ 第二组 | 208,288 | 输出错误0 |
| PuschRx.run 平坦无噪声 | 2,971,063 | payload错误0、CRC=0 |
| PuschRx.__call__ 两径18dB AWGN | 4,706,278 | payload错误0、CRC=0 |
| 共同算法合成闭环发射侧 | 205,089 | 使用实际设备生成栅格 |
| 共同算法合成闭环接收侧 | 2,975,437 | 完整TB错误0、CRC=0 |

闭环是将共同参数下PDSCH发射API真实输出的频域栅格，经host静态复信道乘法后作为PUSCH接收输入。这仅是验证共同计算内核、数据布局与API上下层接口衔接的合成测试，不代表真实下行/上行无线协议或真实基站间接口。未分配资源的保护在原生 PDSCH C++ 测试单独验证。所有日志及参考参数见 `evidence/`。

## 复现

在 WSL Ubuntu-22.04 内、本目录下：

```bash
bash build.sh
bash run.sh simx 0
bash run.sh rtlsim 1
bash run_pdsch.sh simx
bash run_pdsch.sh rtlsim
bash run_python.sh
```

输出目录 `$HOME/vortex-cuphy-api-20261125`。前置条件为已存在的 Vortex Runtime、之前生成的 native kernel 二进制与本机 Aerial CUDA SDK 类型头（`cuda-headers/`），不需要 CUDA 运行库。`CUPHY_VORTEX_ASSET_DIR` 可指向可移植的静态内核资源目录。原 Aerial 仓库未被修改。

## 后续

下一步扩展实际 Aerial 配置对象/通用RB与MCS、HARQ和其他信道，推动原版C++/pyAerial示例适配统一后端，并逐步实现原生驱动、异步队列与系统控制面。最终仍需真实 Vortex FPGA 及香山主机验证。
