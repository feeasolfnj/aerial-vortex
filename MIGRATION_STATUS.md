# Aerial CPU + Vortex 移植阶段记录（2026-11-27）

目标：将本机 Aerial 的物理层计算转移至 Vortex，宿主 CPU 负责配置、仿真和调度，逐步消除 NVIDIA GPU 依赖。Aerial 源码版本 `4f65f97`，Vortex v3.0 `7fe1936`。原 SDK、已有 PUSCH/PDSCH 移植和数据均保留。

## 已验证项目

| 模块 | 当前验证范围 | 证据位置 |
|---|---|---|
| PUSCH 完整链路 | 官方 notebook 默认273RB/MCS2/QPSK/1Tx2Rx/TDL-A，四个BG2/Z352码块，0/20 dB均无TB/CRC错误；此前50RB五档 SNR | `aerial-vortex-official-notebook/evidence/rb273-mcs2/notebook-simx-1slots.json` |
| PUSCH 参数通用化 | 生成式配置，BG1/BG2、CRC16/24A/24B、多码块、QPSK/16QAM/64QAM、WFreq4/WFreq；50/51/273/48/25/127 RB代表工况全码字和栅格通过；127RB五码块不等长E | `aerial-vortex-official-notebook/README.md` |
| RV0–RV3 / HARQ | 50 RB BG2及51 RB BG1；全部RV发射栅格精确一致；四份RV软信息的合并、重置，设备软缓冲最大误差0；拒绝无初始TB重传 | `aerial-vortex-official-notebook/evidence/rb50-mcs2/final-harq-simx.json`、`aerial-vortex-official-notebook/evidence/rb51-mcs9/final-harq-simx.json` |
| PUSCH channel measurement | OAI 50RB benchmark完整计算区域（接收功率、分RB噪声平均、RSSI、CQI）及 Aerial RSSI/RSRP/前后均衡SINR；独立SimX/RTLsim通过，Aerial 273RB链路两新增驻留阶段通过 | `aerial-vortex-measurement/README.md` |
| DFT / IDFT、时域 OFDM | OAI/XSAI 2048点INT16 benchmark 原K3 RVV逐位核对（两方向、两缩放、9类输入）；Aerial FP32 128–8192点FFT/IFFT、53种DFT-s-OFDM变换尺寸、CP与栅格映射；SimX全扫描、RTLsim代表工况；273RB的Aerial时域桥接链路恢复完整TB | `aerial-vortex-fft/README.md` |
| MIMO / MU-MIMO | 1–4空间层、最多8Rx，Type-1 FD-OCC、WFreq/WFreq4、完整噪声协方差、原Aerial公式MMSE/LLR、QPSK至256-QAM；两层25/273RB、四层12RB、同频双用户25RB完整TB，RTLsim 4RB两层完整TB及四层核对均通过 | `aerial-vortex-mimo/README.md` |
| PUSCH UCI / UL-SCH | ACK短码打孔与长码独占RE、CSI1/2、共享Gold x/y处理、动态CSI2设备长度选择、运行时SCH码长、UCI-only、Polar两段；1/2/4层12组SimX、2组完整RTLsim通过 | `aerial-vortex-pusch-uci/README.md` |
| PDSCH TX、PUSCH RX 原生子集 | 固定 50RB/MCS14/16QAM/BG1 Z352、原版 cuPHY ABI 子集、SimX/RTLsim | `aerial-vortex-cuphy/README.md` |
| LDPC | BG1/Z224、BG1/Z352、BG2/Z256；原生编码、解码、CRC、速率匹配与速率恢复 | `aerial-ldpc/`、`aerial-pusch-decoder/`、`aerial-vortex-official-notebook/` |
| SRS TX/RX | 官方 notebook 272 RB、单端口、4Rx、comb2、原始宽窄 MMSE 及相位校正 | `aerial-vortex-reference-signals/reference-signals-simx.json` |
| CSI-RS TX/RX | 官方 notebook 273RB、Row6、8Tx/2Rx，18行映射均通过设备独立测试 | 同上 |
| PUCCH F0 | 19种 HARQ/SR 候选 + DTX、相关峰 | `aerial-vortex-control/control-simx.json` |
| PUCCH F1 | 11种4–14符号、Wf/Wt、时频解扩及判决，无跳频 | 同上 |
| PUCCH F2 | 1、2、3、4、5、7 RB、1–2符号，完整UCI译码 | `aerial-vortex-control/uci-simx.json` |
| PUCCH F3 | 1–4RB、4/5/8/10/14符号，QPSK及π/2-BPSK、IDFT、完整UCI译码 | `aerial-vortex-control/f3-simx.json` |
| PRACH | 长/短序列、256/1024点 IFFT、PDP及前导检测；非限制集合 | `aerial-vortex-control/control-simx.json` |
| Polar | CRC6/11、PC、N<=1024、列表1/2/4/8、三种速率匹配及二码块分段 | `aerial-vortex-control/polar-simx.json` |
| Simplex、Reed-Muller | K=1..11，原版码本与软译码 | `aerial-vortex-control/uci-simx.json` |
| PDCCH TX | 聚合1/4/8/16、REG交织/非交织、CRC24C、Polar、DMRS和资源映射 | `aerial-vortex-control/downlink-simx.json` |
| SSB/PBCH TX | Lmax=4/8/64，PBCH载荷、PSS、SSS、DMRS等栅格全量核对 | 同上 |

参考与控制后端包含42个编译后的原生设备阶段（参考信号10、控制/广播信道32）；最后一次控制信道五项回归（control、polar、downlink、uci、f3）均通过。参数通用化PUSCH后端使用15个设备阶段，上一轮6组配置完整码字、栅格、译码前LLR符号和双接收路径回归均通过，两组HARQ回归通过。11月26日新增信道测量6个独立设备阶段（OAI 4、Aerial 2），其中Aerial两阶段已作为可选测量加入PUSCH管线，273RB双接收路径复测通过。新后端均在Vortex SimX的2核、每核4 Warp、每Warp 32线程上测试，进程映射检查无CUDA运行库。PUSCH/PDSCH原生API和信道测量另有RTLsim证据。

DFT/IDFT 与时域 OFDM 再新增13个原生设备阶段。定点SimX 147,456个INT16分量与原K3 RVV逐位一致，benchmark单次DFT/IDFT均61,788周期；RTLsim单次62,531周期。浮点与Bluestein在SimX上全尺寸独立数值回归通过，并有RTLsim代表尺寸验证。Aerial 273RB/MCS2双接收天线、4096点14符号时域桥接，完整1697字节TB的两个接收路径均CRC=0且逐字节一致。

MIMO 新增8个原生设备阶段，并复用9个编码/译码阶段，支持两层和四层单码字以及同步两UE的独立码字与联合均衡。273RB两层的8个码块含两种不同E长度，3397字节TB正确；四层8Rx的1697字节TB使用纯DMRS残差估计协方差也正确。RTLsim另有两层4RB从编码到译码完整链路。所用原Aerial WFreq系数、MMSE公式与独立矩阵参考已经核对，尚非正式cuPHY多层API。

11月27日新增 PUSCH UCI 5个设备阶段，复用LDPC/MIMO及原生控制编码后端构成31阶段的统一设备测试管线。12组SimX场景（含18位Polar ACK、四层、双段361位CSI2、3组动态CSI2）与2组RTLsim完整链路全部控制比特、TB/CB CRC正确。2个25RB两层动态CSI2场景的同一份LDPC速率匹配/恢复二进制处理G=25712/25888，动态长度来自真实解码CSI1。独立资源描述符随机160组，其中159组有效通过、1组非法/容量不足拒绝。仍待正式cuPHY/FAPI接口和动态控制的完整状态契约。

## 尚未完成整体替换的工作

1. **通用 PUSCH/PDSCH 参数和接收路径**：273 RB默认配置、多码块以及BG1/BG2的生成式参数已验证代表工况；原生RV和单TB软合并已验证，但完整多HARQ进程、NDI翻转管理、LBRM仍待移植。1–4层、最多8Rx及同步同频双UE的代表性收发已完成；仍需连入原生cuPHY统一API，扩展更大规模MIMO、通用多UE层/资源映射、各UE独立DMRS/时延、不同DMRS类型与符号、MCS表1/2、全部提升尺寸覆盖、1–3RB及起始RB。不能声称所有组合已经验证。
2. **更多物理层算法以及边界处理**：PUCCH F1/F3 跳频、SRS多端口/跳频/多配置、PUSCH UCI/CSI2扩展（多报告、DTX契约、多DMRS/跳频/DFT-s-OFDM、多UE等）、独立 CFO/TA、波束赋形/预编码及真实多小区；格式4在该Aerial版本的FAPI校验源码仍有支持TODO，不将它虚报为已完成。
3. **神经网络和仿真**：TensorRT/神经接收机计算图、原版gpu3gppchan的CDL空间信道、全量CUDA模型的数值/BLER对齐。当前SRS/CSI-RS notebook改用原有TDL-C选项的CPU适配。
4. **统一 API/运行时**：将各已验证设备模块接到正式统一的 cuPHY 管线，用Vortex队列替代CUDA流和图、设备内存和张量适配，完善多资源并发、实时控制面FAPI和硬件I/O。当前控制/参考信号适配是单资源的Python/C host接口，不是整个原版cuPHY动态库的通用替换。独立测量及2048点DFT/IDFT已完成对应benchmark计算区，八项传统计算指标已有Vortex实现，但仍待统一 `bench.py` 入口。Aerial完整链路已通过新增时域OFDM桥接，尚无USRP设备I/O、实时同步验证；转换预编码Bluestein计算后端仍待接入统一PUSCH配置与收发管线。
5. **正式验证**：Aerial官方完整测试数据集、不同SNR/种子的大样本比较、性能优化和真实Vortex FPGA。现有非notebook控制/广播信道结果为独立参考的合成输入测试。

因此目前是**主物理信道代表工况已广泛移植并跑通**，并非“整个 Aerial 软件所有配置已完全移植”。

## 推荐下一阶段顺序

继续完善完整多进程HARQ（含NDI与LBRM）、DFT-s-OFDM与通用MIMO/UCI配置 → 将上述已验证物理信道接入统一cuPHY后端及官方C++测试 → AI/实时/FPGA。已验证273RB单层及两层的完整链路、四层及同步双UE代表工况，以及PUSCH UCI和动态CSI2的代表性完整链路。
