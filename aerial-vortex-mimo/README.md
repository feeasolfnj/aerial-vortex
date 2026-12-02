# Aerial 多层 MIMO / MU-MIMO 原生 Vortex 后端（2026-11-26）

本阶段在既有 Aerial 单层后端之外新增可接收多天线 IQ 的原生 Vortex 后端。Aerial SDK `4f65f97`、Vortex v3.0 `7fe1936`。运行环境为 CPU + SimX/RTLsim，不使用 NVIDIA GPU 或 CUDA 运行时。原单层 notebook 后端保留。

## 计算流程

1. 单码字按 `d[L*m+l]` 映射到 L 个空间层，或者将两个独立单层 UE 的码字分别映射到两个并发端口。宿主按配置生成已知 Gold QPSK 参考序列，设备进行 QAM 调制、Type-1 DMRS 端口映射和功率缩放，支持端口 0–3 的两个 CDM 组和频域正交码。
2. 从多个接收天线的 DMRS 提取导频、Gold 去扰并分离 FD-OCC。参考路径使用独立的四音 LS 计算。提供线性插值以及 Aerial 旧窗式原始 `WFreq4`/`WFreq` 滤波路径；后者读取 SDK `testVectors/cuPhyChEstCoeffs.h5` 中的真实滤波、移相和反移相系数，处理两个 DMRS 网格以及频域下边缘、中心、上边缘。
3. 估计接收噪声/干扰协方差 `Rww`。<=2 层可使用 DMRS 未使用的 CDM 组；>2 层可接收独立噪声 RE，或使用相邻导频对（排除当前对）拟合信道，计算当前对的残差并按静态信道假设修正额外估计噪声。对角/完整复数协方差、对角加载和轻度收缩均可用。该残差估计是独立的静态信道适配，不声称等同所有 Aerial 噪声协方差 CUDA 实现。
4. 依据真实 Aerial `cuPHY/src/cuphy/channel_eq/channel_eq.cu` 的 `eqMmseCoefCompHighMimoKernel` / legacy MMSE 数学关系，计算 `M=H^H Rww^-1`、`G=I+MH`、`Ree=G^-1`、`C=Ree M`。Vortex 采用复数 LDL^H 及三角求解，支持 1–4 层、最多 8 根接收天线。与原版一致，偏置校正系数上限为 10、误差精度上限为 10000。
5. 检测每一层的复数符号、计算 max-log QAM LLR（QPSK/16/64/256-QAM）；按原码字层顺序输出。MU-MIMO 可直接在设备中分别输出两个 UE 的 LLR，供独立解扰和 LDPC 译码。

`kernel.cpp` 实现 8 个原生阶段；`host.cpp` 是 Vortex 内存/队列/周期采集接口；`backend.py::receive()` 可直接接收 IQ、导频序列、配置等，不要求真实信道 H 或发送数据。实际模拟信道是独立的测试阶段，真实 H 只用于测试发射到接收的模型和误差计算，不传给接收器。多层完整 TB 流程中，编译已有的 9 个编码/译码阶段，配置取自上游 `get_tb_size`、BG/Zc 规则。38.212 速率匹配按 `Qm*layers` 分组分配 E，支持码块 E 不等长。两个码字/联合均衡/解码的缓冲都驻留同一 Vortex 设备；CPU 读取中间结果只用于独立核验，不参与矩阵运算和译码。

## 已验证的范围

SimX 使用 2 核 × 4 Warp/核 × 32 线程/Warp；RTLsim 等配置。基础独立测试覆盖 1×2、2×2、2×4、3×4、4×4、4×8、2×4 256-QAM，以及近退化秩信道（前一数字为空间层数，后一数字为接收天线数）。包含静态、平滑选择性多径、对角和相关噪声。除近退化信道诊断外，代表正常工况原始 LLR 硬判决错误数为 0；退化信道有真实分离困难，仍与独立 MMSE/LLR 数值和硬判决一致，不能将其解释为可靠译码。

所有阶段使用独立的 NumPy FP64 矩阵计算、分块 LS 和 max-log 距离进行逐项比较；基准接收器的 `receive()` 与完整测试路径在相同输入上逐项相等。覆盖全码字、速率匹配比特、Gold 解扰后 LLR、CRC 和最终 TB。GF(2) 编码参考求解真实稀疏图，不调用原设备编码内核或 CUDA。

| 代表场景 | 资源 | 层/接收天线 | 调制 | TB 或 UE | CB | 校验 |
|---|---:|---:|---|---:|---:|---|
| SimX 单用户 | 25 RB | 2/4 | MCS14,16-QAM | 1793 B | 2，BG1/Z352 | CRC=0，payload逐字节相同 |
| SimX 单用户，DMRS 残差 | 12 RB | 4/8 | MCS14,16-QAM | 1697 B | 2，BG1/Z320 | CRC=0，payload逐字节相同 |
| SimX 单用户，大带宽 | 273 RB | 2/4 | MCS2,QPSK | 3397 B | 8，BG2/Z352 | CRC=0，payload逐字节相同 |
| SimX 双用户 MU-MIMO | 同一25 RB | 2（1+1）/4 | MCS14,16-QAM | 896 B + 896 B | 各1，BG1/Z352 | 两个 RNTI、两份独立 TB 均 CRC=0 |
| RTLsim 单用户完整链路 | 4 RB | 2/4 | MCS9,QPSK | 177 B | 1，Z144 | CRC=0，payload逐字节相同 |

273 RB 的 `G=144144`，共有 36,036 个物理数据 RE。前四码块 E=18,016，后四码块 E=18,020（均为 4 的倍数）。码字和扰码比特逐位一致，全部八码块一次迭代完成；不是仅把同一单层码字复制到多个天线。

双用户使用 RNTI 1234、5678、FD-OCC 端口 0、1，各自不同 TB 和 Gold 扰码，在同一 RE 上叠加发送、联合估计和均衡。设备分离两份 LLR 后独立译码，两份数据都正确。本次是同步、同 RB/调制的双用户代表工况，不含多 UE 调度器和各 UE 独立频偏/时延。

四层八接收天线 64-QAM 的 WFreq/WFreq4 适配中，原系数需要对齐 CDM2 导频幅值；初次使用单位幅值的诊断与最终 sqrt(2) 导频配置分别保留。最终在相同代表性输入中，原始硬判决错误从 5883 变为 0，信道 NMSE 从约 0.0861 降至 0.000368。同时对 3×4、4×8 的接收 IQ API 和无需独立噪声观测的 DMRS 残差估计作了独立矩阵核对。该对照是解决导频幅值/滤波归一化口径不一致，不是性能加速结果。

## 重现

```bash
cd $REPO_ROOT/aerial-vortex-mimo
bash build.sh
bash run.sh
bash run.sh --case 2x4 --case 4x8 --estimator wfreq --receiver-check
bash run.sh --case 3x4 --case 4x8 --estimator wfreq --dmrs-residual --receiver-check
VORTEX_DRIVER=rtlsim bash run.sh --case 2x2 --case 4x4 --estimator wfreq
VORTEX_DRIVER=rtlsim bash run.sh --case 4x4 --estimator wfreq --dmrs-residual
bash build.sh 25 14 2
bash run.sh --profile rb25-mcs14-l2 --estimator wfreq
bash build.sh 12 14 4
bash run.sh --profile rb12-mcs14-l4 --estimator wfreq --dmrs-residual
bash build.sh 273 2 2
bash run.sh --profile rb273-mcs2-l2 --estimator wfreq
bash build.sh 25 14 1
bash run.sh --profile rb25-mcs14-l1 --multiuser --estimator wfreq
bash build.sh 4 9 2
VORTEX_DRIVER=rtlsim bash run.sh --profile rb4-mcs9-l2 --estimator wfreq
```

WSL 构建、原始 JSON、各配置生成的 profile 资产保存在 `$HOME/vortex-mimo-20261126/`，归档见 `evidence/`。JSON 中的周期数是 Vortex 各阶段的每次设备启动前后，各核 MCYCLE 最大增量相加；不计宿主机和模拟器墙钟时间、数据上传/下载、CPU 参考和测试输入生成。固定输入单次测量不是性能统计，也不是 FPGA 实机耗时。

## 边界

完成的是原生 MIMO 计算后端与代表性完整 TB 收发测试，而非所有上游 Aerial CUDA MIMO kernel 的逐行移植。当前限定：FP32、频域静态/缓慢变化信道、一个 Type-1 DMRS 符号、CDM2、端口0–3、单码字、频域连续资源、每层相同调制，默认不做任意预编码；独立双用户采用同步配置。没有验证 8 层/64 接收天线 Massive MIMO、不同用户时频配置、Type-2 DMRS、多个 DMRS 符号与时域插值、SRS 驱动波束赋形、实际多普勒/CFO、GPU 原始半精度舍入或全套官方测试向量。cuPHY 统一原生 API、原版多层 notebook 配置、调度控制面、FPGA/USRP 仍需进一步集成。当前测试数据包含多个代表性完整 TB，而不是统计充分的 BLER 曲线。
