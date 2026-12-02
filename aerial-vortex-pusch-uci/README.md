# PUSCH UCI + UL-SCH 原生 Vortex 移植（2026-11-27）

基于本机 Aerial SDK `4f65f97` 和 Vortex `7fe1936`。在已有的 LDPC、MIMO、Polar/RM/Simplex 实现基础上加入 PUSCH UCI 资源分配、复用、解复用、短 ACK 占位符、打孔，以及 CSI Part 1 驱动的 CSI Part 2 动态长度控制。仍为独立 Vortex 后端，不是整个 cuPHY 的统一 ABI 替换。

## 1. 对齐的原 Aerial 代码

- `5GModel/nr_matlab/pxsch/rateMatchSeqLenTx.m`：根据数据存在标志、FAPI alpha/beta、码块 K 总和、资源容量、UCI 比特数及 CRC 长度计算 HARQ、预留 HARQ、CSI1、CSI2、UL-SCH 的 E/G。
- `compute_uciOnPuschMux_descriptor.m`、`uciUlschMultiplexing.m`：从第一个 DMRS 后的可用数据符号分配 ACK，按资源列表的 stride 选择 RE；CSI1 避开预留 ACK；CSI2 和 UL-SCH 在短 ACK 条件下可被覆盖。
- `scramble_uci_pusch.m`、`standalone_simplex/simplexEncode.m`：先复用再使用共同的 Gold 序列；`x` 输出为 1，`y` 重复前一个**已经扰码**的比特。1-bit 短码在解扰时对 `y` 使用前一位的 Gold 比特。
- `cuPHY/src/cuphy/uci_on_pusch/uciOnPusch_segLLRs{0,1,2}.cu` 和 `uciOnPusch_csi2Ctrl.cu`：在接收后分离 ACK/CSI1，再从已解码 CSI1 的多个字段聚合查表获得 CSI2 比特长，确定较后阶段的速率匹配长度并分离 CSI2/UL-SCH。

使用上述源码的数学和描述符语义；输入输出参考独立生成，并非直接运行原版 CUDA 可执行文件。每个测试配置的 `case.json` 保存相关源文件 SHA-256。

## 2. 实现结构

| 部分 | 实现 |
|---|---|
| `plan.py` | 宿主控制面计算 E/G、RE 资源分配。TX 采用排序列表与删除，RX 采用独立网格掩码与累计秩/stride；二者每一位置比较。 |
| `kernel.cpp` | 5 个新增原生阶段：短 UCI 编码、复用+Gold 扰码、解复用+正确解扰/擦除、CSI2 查表与长度计算、短码/Polar 分段输出连接。 |
| 已有控制后端 | 在同一 Vortex 设备上复用 Polar 编码、速率匹配/恢复、SCL 译码、RM 三阶段、Simplex 译码和 Gold 序列计算。独立配置和参考仍使用原 Aerial 的码本与可靠度表。 |
| 已有 MIMO/LDPC | 8 个无线阶段、9 个编码/译码阶段：CRC、LDPC、速率匹配、QAM/空间层、Type1 DMRS、MIMO 估计/均衡/LLR、速率恢复/译码。UCI 模式下 UL-SCH 不单独扰码；解复用后不再次解扰。 |
| `pusch_uci.py::receive_uci()` | 接收接口输入实际设备 LLR 缓冲、Gold 缓冲、资源配置及已配置的 ACK/CSI1/静态或动态 CSI2 元数据。输出独立控制比特、译码状态和已解扰 SCH LLR 缓冲，真实发送比特只作为可选测试断言。 |

共 31 个可载入设备阶段（复用的单独 SCH 解扰阶段在 UCI 路径中不执行）。UL-SCH 与 UCI 编码、共享扰码、调制、均衡、LLR 分离和分别译码均在同一 Vortex 设备上完成，中间数据无需回到 CPU 做通信算子计算。CPU 负责配置、描述符生成、准备已知参考导频与测试信道参数及独立正确性验证；设备执行实际的频域测试信道乘加。动态 CSI2 控制读取已解码的 CSI1，在设备上输出 `A2, index, E_CSI2, G_SCH`，宿主据此生成新的资源描述符。LDPC 的 runtime G 通过 UCI 编译选项的运行时参数传入，保留非 UCI/HARQ 旧路径；不要求按 CSI2 每种长度重新编译。

短 ACK（1/2 位）覆盖的 SCH/CSI2 LLR 是 0，仍保留该编码序列的原长度；长 ACK（3 位以上）占独立 RE，从 SCH 的可用长度中扣除。1/2 位 Simplex、3–11 位 RM、12 位及以上 Polar 均有测试。Polar 可按 38.212 的条件分成两个 CB，奇数 A 的补位在重组时删除。

## 3. 正确性回归

Vortex 配置 2 核、每核 4 Warp、每 Warp 32 线程。控制与数据发射通过带相关噪声的平滑选择性频域信道（合成 35 dB，非实测射频）。

| 工况 | RB | 空间层 | ACK/CSI1/CSI2 原始比特 | SCH 码长 G | SCH / CSI2 打孔数 | 原始 TB 字节 |
|---|---:|---:|---|---:|---:|---:|
| `ack1-data` | 25 | 1 | 1 / 0 / 0 | 13200 | 16 / 0 | 896 |
| `ack1-csi` | 25 | 1 | 1 / 8 / 16 | 12828 | 4 / 12 | 896 |
| `ack2-dynamic` | 25 | 2 | 2 / 18 / 24 | 25712 | 0 / 32 | 1793 |
| `ack2-dynamic-alt` | 25 | 2 | 2 / 18 / 16 | 25888 | 24 / 8 | 1793 |
| `long-ack` | 12 | 2 | 5 / 14 / 0 | 6140 | 0 / 0 | 528 |
| `polar-ack` | 12 | 2 | 18 / 0 / 0 | 6068 | 0 / 0 | 528 |
| `ack0-csi` | 12 | 1 | 0 / 1 / 24 | 2764 | 0 / 0 | 261 |
| `four-layer` | 12 | 4 | 1 / 8 / 16 | 24944 | 0 / 16 | 1697 |
| `uci-only` | 4 | 1 | 2 / 8 / 20 | 0 | 0 / 26 | 无 TB |
| `uci-only-segmented` | 12 | 1 | 2 / 8 / 361 | 0 | 0 / 26 | 无 TB |
| `rtl` | 4 | 1 | 1 / 5 / 0 | 1018 | 12 / 0 | 88 |
| `rtl-dynamic` | 4 | 1 | 2 / 12 / 16 | 870 | 0 / 18 | 24 |

以上 12 个 SimX 完整测试均通过，所有已配置的 UCI 原始比特、Polar CRC 和（如有）用户数据、TB/CB CRC 正确；每组扰码后硬判决错误均为 0。TX 上逐位比较了数据 GF(2) 独立码字、UCI 编码、复用占位符、共同 Gold 序列和最终扰码比特；RX 对全部分离出的 LLR 逐项比较，包括打孔的准确零值、短码 y 及忽略的 x 占位位置。`uci-only-segmented` 的 CSI2 E=3106，奇数361位由两个 Polar CB 正确还原。

最终 RTLsim 完整验证 `rtl`（88 字节 TB、ACK1 + CSI1 5位）和 `rtl-dynamic`（24 字节 TB、ACK2 + CSI1 12位、动态 CSI2 16位），两组数据及控制信息均正确，CRC 均通过。无需真实发送比特的 `receive_uci()` 接口在动态 CSI2、四层 MIMO 及纯 UCI 三组输入上另行复测，输出控制比特、动态长度及 SCH LLR 与完整链路逐项一致。

两个 25 RB 动态工况传输完全相同规模的两层 TB，但 CSI1 字段组合分别为 5 和 2，动态得到 CSI2 A2=24/16，E=480/304，SCH G=25712/25888。两组 `stage12.vxbin`（数据速率匹配）和 `stage14.vxbin`（数据速率恢复）分别逐字节相同，而输入 G 不同，证明不是针对 CSI2 长度硬编码的二进制。

独立资源描述符测试：1 个手算位置的精确对照、160 个随机工况，其中 159 组有效配置通过独立双路径核对、1 组容量不足或不合法配置被拒绝；148 组具有不同 DMRS 或 DMRS 前的数据符号，44 组短/零 ACK，43 组无 SCH。这是配置层的扩展测试，完整无线链路仍为下述固定 DMRS 口径。

## 4. 运行方法

```bash
cd $REPO_ROOT/aerial-vortex-pusch-uci
bash build.sh ack1-data ack1-csi ack2-dynamic ack2-dynamic-alt long-ack polar-ack ack0-csi four-layer uci-only uci-only-segmented rtl rtl-dynamic
bash run.sh ack1-data ack1-csi ack2-dynamic ack2-dynamic-alt long-ack polar-ack ack0-csi four-layer uci-only uci-only-segmented rtl rtl-dynamic
bash run.sh --receiver-only-check rtl-dynamic four-layer uci-only
VORTEX_DRIVER=rtlsim bash run.sh rtl rtl-dynamic
PYTHONPATH=$HOME/vortex-aerial-ldpc-20261125/python-deps python3 test_plan.py
```

WSL 根目录 `$HOME/vortex-pusch-uci-20261127/`，完整 JSON、源码配置、构建记录和二进制校验见 `evidence/`。所有周期均为各内核启动前后 Vortex 硬件模型 MCYCLE 各核最大增量，不能直接作为 FPGA 微秒耗时；合成信道的单次正向结果不是统计充分的 BLER 曲线。使用 `/proc/self/maps` 核验 Vortex runtime 被载入且无 `libcuda.so`、`libcudart.so`。

## 5. 剩余集成边界

- 已验证普通 CP-OFDM、同一 PUSCH 的一个 Type1 DMRS（CDM2）、连续 RB 和 1/2/4 层，支持静态 UCI 长度、单报告多字段 CSI2 表（动态带 SCH）。尚需完成真实 FAPI 描述符、多个 CSI2 报告/动态 UCI-only、多个 DMRS 的完整无线管线、CDM1/PTRS/跳频、DFT-s-OFDM、跨 UE UCI 调度的集成。
- 短 UCI 输出基础软置信度，尚未复制正式 DTX、DTX 阈值、状态报告 ABI 和所有 CSI2 失败处理策略。ACK=0 的预留资源已支持，不意味着已经完成 DTX 检测。
- 未声称与原 CUDA 半精度/原版 Fast-SSC 调度逐位相同；当前 UCI Polar 使用已验证的 FP32 SCL 替代后端。实际 HARQ 的多 TB 过程管理、cuPHY 统一 API 以及射频实时接口仍为后续工作。
