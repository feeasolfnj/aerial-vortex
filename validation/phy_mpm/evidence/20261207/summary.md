# Vortex 与 XSAI Benchmark 对齐复测（2026-12-07）

统一 Vortex SimX 2 核、4 Warp/核、32 线程/Warp、128线程/Block；Vortex `7fe1936`、Aerial `4f65f97`、移植源 `47a70a4`。11 类驱动分别执行一轮关闭详细计数、三轮开启，全部正确性验证通过。每个驱动三轮原始 MPM 计数一致，开启与关闭计数的对应阶段周期一致（CPU host直接报告退休指令时也核验指令数）。仅设备模型周期；2.2 GHz 是假设频率换算，不是 FPGA 实测。编码、译码、估计、符号处理采取 Aerial 原生或 Aerial 派生运行路径；测量、LLR、DFT/IDFT 另提供 XSAI 兼容路径以严格匹配固定点口径。兼容路径不能标为原版 Aerial CUDA 算法。原始源码未覆盖。

## 主要周期结果

| 模块 | 路径 | 周期 | 2.2GHz 换算 μs | 退休指令 | 正确性 |
|---|---|---:|---:|---:|---|
| DLSCH 编码 | Aerial native | 54,912 | 24.960 | 21,641 | PASS |
| ULSCH 译码（50 RB） | Aerial native | 2,286,478 | 1039.308 | 1,298,422 | PASS |
| ULSCH 译码（24 RB） | Aerial-derived single-CB | 1,937,569 | 880.713 | 634,525 | PASS |
| ULSCH 译码（参考） | Aerial native | 1,418,772 | 644.896 | 749,132 | PASS |
| PUSCH 信道估计 | Aerial native, size matched | 56,535 | 25.698 | 17,120 | PASS |
| PUSCH 信道估计（不含噪声） | Aerial native diagnostic | 45,094 | 20.497 | 14,290 | PASS |
| PUSCH 符号处理 | Aerial native, size matched | 726,892 | 330.405 | 262,249 | PASS |
| PUSCH 信道测量 | XSAI-compatible device path | 33,218 | 15.099 | 9,676 | PASS |
| PUSCH 信道测量（Aerial） | Aerial native, size matched | 17,945.5 | 8.157 | 3,830 | PASS |
| PUSCH LLR | XSAI-compatible device path | 5,461 | 2.482 | 888 | PASS |
| PUSCH LLR（Aerial） | Aerial native arithmetic, size matched | 19,213 | 8.733 | 9,531 | PASS |
| DFT | XSAI-compatible device path | 61,790 | 28.086 | 31,952 | PASS |
| IDFT | XSAI-compatible device path | 61,788 | 28.085 | 31,952 | PASS |
| DFT（Aerial） | Aerial FP32 workload matched | 83,277 | 37.853 | 24,096 | PASS |
| IDFT（Aerial） | Aerial FP32 workload matched | 83,255 | 37.843 | 24,704 | PASS |

## 各模块实际条件

| 模块 | 条件与限制 |
|---|---|
| DLSCH 编码 | 50 RB / MCS9 / BG1 Z224 / 2 CB / 9480 bit / 14400 coded bits; same fixed encoding vector |
| ULSCH 译码（50 RB） | 50 RB / MCS14 / BG1 Z384 / 2 CB / 16136 bit / 30000 LLR / BPSK AWGN 20 dB / 8-bit / max 5 / 1 actual; independently generated random input |
| ULSCH 译码（24 RB） | 24 RB / MCS14 / BG1 Z384 / 1 CB / 7808 bit / 14400 LLR / BPSK AWGN 20 dB / 8-bit / max 5 / 1 actual; no CB CRC |
| ULSCH 译码（参考） | 50 RB / MCS9 / Z224 / 2 CB / 9480 bit / 14400 LLR / noiseless; magnitude differs from XSAI reference |
| PUSCH 信道估计 | 50 RB / 13 symbols / 3 DMRS / 1Rx 1L / LS averaged over pilots, WFreq4 interpolation and residual noise; differs from XSAI per-DMRS estimate+measurement |
| PUSCH 信道估计（不含噪声） | Same inputs; RX DMRS, LS, interpolation only |
| PUSCH 符号处理 | 50 RB / 106 carrier / 13 symbols / 3 DMRS / 1Rx 1L / 16QAM / 6900 valid RE, 27600 LLR; native half arithmetic and 5 stages |
| PUSCH 信道测量 | 50 RB / 106 carrier / FFT2048 / 13 symbols / 1Rx 1L / first DMRS / xorshift seed20261022; 3 calls mean, exact OAI reference |
| PUSCH 信道测量（Aerial） | 50 RB / 106 carrier / 1Rx 1L / first DMRS / 1 H snapshot; RSSI RSRP SINR vs different OAI semantics; 2 calls mean |
| PUSCH LLR | 600 RE / 16QAM / 2400 output INT16 LLR / seed20261022 / input 608 padded / exact fixed-point formula |
| PUSCH LLR（Aerial） | 600 RE / 16QAM / 2400 output FP16 LLR / one non-DMRS symbol / write each output once; no equalization or descrambling |
| DFT | 2048-point INT16 / Q15 / scale1 / seed20261022 / exact original RVV reference |
| IDFT | 2048-point INT16 / Q15 / scale1 / seed20261022 / exact original RVV reference |
| DFT（Aerial） | 2048-point FP32 complex / unitary / same IQ samples converted to FP32; independent FP64 reference |
| IDFT（Aerial） | 2048-point FP32 complex / unitary / same IQ samples converted to FP32; independent FP64 reference |

## 八项横向对照的 MPM 指标

| 模块 | 周期/任务 | 退休指令/任务 | Warp 占用率 (%) | SIMT 利用率 (%) | 调度器空闲 (%) | 数据依赖停顿 (%) | ALU 停顿 (%) | LSU 停顿 (%) | I-cache 命中 (%) | D-cache 读命中 (%) | D-cache 写命中 (%) | 分支发散 (%) | 平均加载延迟 (cycle) | 局部存储冲突/任务 | D-cache Bank 停顿/任务 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DLSCH 编码 | 54,912 | 21,641 | 83.88% | 80.88% | 79.89% | 28.52% | 0.00% | 0.00% | 97.40% | 80.11% | 3.30% | 11.77% | 46.31 | 2,786 | 2,753 |
| ULSCH 译码（50 RB） | 2,286,478 | 1,298,422 | 97.83% | 95.19% | 71.60% | 54.60% | 0.00% | 0.00% | 99.97% | 68.67% | 62.50% | 13.06% | 40.40 | 248 | 331,003 |
| PUSCH 信道估计 | 56,535 | 17,120 | 58.65% | 95.43% | 84.56% | 30.95% | 0.00% | 0.00% | 98.29% | 76.09% | 0.00% | 6.50% | 28.99 | 0 | 9,841 |
| PUSCH 符号处理 | 726,892 | 262,249 | 93.16% | 99.47% | 81.92% | 60.16% | 0.00% | 0.00% | 99.79% | 81.55% | 4.50% | 0.36% | 299.75 | 0 | 312,449 |
| PUSCH 信道测量 | 33,218 | 9,676 | 43.24% | 44.87% | 85.10% | 37.82% | 0.00% | 0.00% | 99.20% | 14.79% | 0.00% | 1.94% | 47.05 | 0 | 1,556.7 |
| PUSCH LLR | 5,461 | 888 | 84.92% | 99.04% | 90.85% | 83.43% | 0.00% | 0.00% | 97.30% | 51.05% | 0.00% | 1.64% | 297.65 | 0 | 345 |
| DFT | 61,790 | 31,952 | 98.68% | 100.00% | 73.88% | 38.89% | 0.00% | 0.00% | 98.41% | 72.21% | 47.12% | 0.00% | 94.26 | 9,840 | 12,960 |
| IDFT | 61,788 | 31,952 | 98.64% | 100.00% | 73.87% | 38.90% | 0.00% | 0.00% | 98.41% | 72.17% | 47.12% | 0.00% | 94.28 | 9,840 | 12,983 |

## 全部测试的 MPM 指标

| 模块 | 周期/任务 | 退休指令/任务 | Warp 占用率 (%) | SIMT 利用率 (%) | 调度器空闲 (%) | 数据依赖停顿 (%) | ALU 停顿 (%) | LSU 停顿 (%) | I-cache 命中 (%) | D-cache 读命中 (%) | D-cache 写命中 (%) | 分支发散 (%) | 平均加载延迟 (cycle) | 局部存储冲突/任务 | D-cache Bank 停顿/任务 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DLSCH 编码 | 54,912 | 21,641 | 83.88% | 80.88% | 79.89% | 28.52% | 0.00% | 0.00% | 97.40% | 80.11% | 3.30% | 11.77% | 46.31 | 2,786 | 2,753 |
| ULSCH 译码（50 RB） | 2,286,478 | 1,298,422 | 97.83% | 95.19% | 71.60% | 54.60% | 0.00% | 0.00% | 99.97% | 68.67% | 62.50% | 13.06% | 40.40 | 248 | 331,003 |
| ULSCH 译码（24 RB） | 1,937,569 | 634,525 | 52.65% | 95.30% | 83.62% | 26.93% | 0.00% | 0.00% | 99.97% | 67.93% | 62.08% | 12.77% | 32.04 | 124 | 150,321 |
| ULSCH 译码（参考） | 1,418,772 | 749,132 | 98.22% | 97.05% | 73.59% | 50.57% | 0.00% | 0.00% | 99.95% | 71.74% | 63.23% | 9.88% | 37.14 | 248 | 183,053 |
| PUSCH 信道估计 | 56,535 | 17,120 | 58.65% | 95.43% | 84.56% | 30.95% | 0.00% | 0.00% | 98.29% | 76.09% | 0.00% | 6.50% | 28.99 | 0 | 9,841 |
| PUSCH 信道估计（不含噪声） | 45,094 | 14,290 | 61.03% | 95.42% | 83.85% | 33.15% | 0.00% | 0.00% | 98.23% | 81.20% | 0.00% | 7.77% | 26.52 | 0 | 9,514 |
| PUSCH 符号处理 | 726,892 | 262,249 | 93.16% | 99.47% | 81.92% | 60.16% | 0.00% | 0.00% | 99.79% | 81.55% | 4.50% | 0.36% | 299.75 | 0 | 312,449 |
| PUSCH 信道测量 | 33,218 | 9,676 | 43.24% | 44.87% | 85.10% | 37.82% | 0.00% | 0.00% | 99.20% | 14.79% | 0.00% | 1.94% | 47.05 | 0 | 1,556.7 |
| PUSCH 信道测量（Aerial） | 17,945.5 | 3,830 | 44.34% | 78.61% | 88.86% | 13.44% | 0.00% | 0.00% | 97.31% | 39.08% | 0.00% | 3.75% | 75.65 | 0 | 1,449 |
| PUSCH LLR | 5,461 | 888 | 84.92% | 99.04% | 90.85% | 83.43% | 0.00% | 0.00% | 97.30% | 51.05% | 0.00% | 1.64% | 297.65 | 0 | 345 |
| PUSCH LLR（Aerial） | 19,213 | 9,531 | 81.16% | 98.71% | 74.91% | 17.28% | 0.00% | 0.00% | 97.54% | 52.44% | 11.47% | 0.11% | 125.40 | 0 | 258 |
| DFT | 61,790 | 31,952 | 98.68% | 100.00% | 73.88% | 38.89% | 0.00% | 0.00% | 98.41% | 72.21% | 47.12% | 0.00% | 94.26 | 9,840 | 12,960 |
| IDFT | 61,788 | 31,952 | 98.64% | 100.00% | 73.87% | 38.90% | 0.00% | 0.00% | 98.41% | 72.17% | 47.12% | 0.00% | 94.28 | 9,840 | 12,983 |
| DFT（Aerial） | 83,277 | 24,096 | 93.47% | 100.00% | 85.20% | 67.74% | 0.00% | 0.00% | 98.47% | 61.90% | 58.93% | 0.00% | 140.24 | 41,416 | 40,143 |
| IDFT（Aerial） | 83,255 | 24,704 | 95.16% | 100.00% | 84.83% | 71.33% | 0.00% | 0.00% | 98.56% | 62.45% | 58.93% | 0.00% | 136.18 | 40,864 | 38,216 |

## 仍不能严格等同的边界

- 信道估计：XSAI 对三个 DMRS 分别调用估计，并在每个 DMRS 内执行接收功率/SNR 等测量。Aerial 当前静态 SISO 实现先汇总三个 DMRS 的 LS，再进行一次 Wiener 插值和残差噪声估计。两者输入规模对齐但运算及计时边界不同。不能简单相减或将两模块强行相加声称完全相同。
- 符号处理：有效 RE、调制和符号数一致；Aerial 的内部 FP16/FP32、融合计算、输出布局与 XSAI INT16 定点路径不同。
- 译码：50 RB 参数采用历史 XSAI 性能日志的 Z384/16136bit/30000 LLR，24 RB 采用 XSAI 默认的资源参数及同一 TBS 计算规则（7808 bit），随机 payload/AWGN 独立生成；不同 RNG 或精度实现不承诺同一输入字节。单 CB 24 RB 复用同一 LDPC 算法，仅调整单 CB 速率恢复及调度，跳过不适用的 CB CRC。
- DFT/IDFT 与 LLR 的 Aerial native 版本仅对齐规模，精度保持原生浮点格式；XSAI-compatible 版本在 Vortex 上执行，不在 CPU 上计算。
- MPM 数据按原始事件总数和对应分母汇总；没有访问的指标为 N/A。事件存在不同统计分母，不能当作互斥的周期分解。
