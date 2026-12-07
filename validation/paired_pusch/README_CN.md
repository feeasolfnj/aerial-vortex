# 独立参考与配对接收验证

[完整实验报告及归档数据](evidence-20261204/AERIAL_VORTEX_ACCURACY_REPORT_CN.md)
记录 80 份官方 5GModel 函数产生的编码参考、932 个配对接收 TB、
以及独立 HDF5 256-QAM LLR 核验。本目录不是完整的官方 Aerial CI 回归套件。

## 使用官方 5GModel 函数产生独立参考

按仓库的[环境准备说明](../../REPRODUCIBILITY.md)构建 Vortex notebook 后端，
安装 GNU Octave 与 Python 依赖。设置 `AERIAL_SDK`、`VORTEX_RUNTIME` 和
`LD_LIBRARY_PATH` 为实际环境路径。下面命令以新目录保存输出：

```bash
export AERIAL_SDK="$HOME/aerial-cuda-accelerated-ran"
export VORTEX_RUNTIME="$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime"
export VORTEX_DRIVER=simx
export LD_LIBRARY_PATH="$VORTEX_RUNTIME:$HOME/vortex-tools/llvm-vortex/lib"
out="$HOME/aerial-vortex-validation"
bash validation/paired_pusch/build_model_profiles.sh "$out/model"
bash validation/paired_pusch/generate_model_batch.sh \
  "$AERIAL_SDK/5GModel/nr_matlab" "$out/model/profiles" "$out/model/profiles" "$out/vectors"
bash validation/paired_pusch/check_model_batch.sh \
  "$out/model/profiles" "$out/vectors" "$out/checks"
python3 validation/paired_pusch/pack_model_hdf5.py \
  --vectors "$out/vectors" --out "$out/official-model-vectors.h5"
```

参考生成不需要 NVIDIA GPU；Octave 直接调用上游 MATLAB 函数，
Vortex 只负责待测编码。历史 HDF5 与比较结果已归档。

## CUDA 与 Vortex 使用同一 IQ 的 BER / BLER 配对测试

第一阶段需要可以执行原版 CUDA pyAerial notebook 的环境与 NVIDIA GPU，
例如对 4 RB / MCS2 / TDL-A 生成参考：

```bash
python3 validation/paired_pusch/generate_cuda_vectors.py \
  --sdk "$AERIAL_SDK" --out "$out/paired-rb4" --rb 4 --mcs 2 \
  --snr -10 -8 -6 -4 -2 0 --trials 100 --delay-profile A
```

第二阶段在 CPU + Vortex 环境中设置对应的 notebook 配置，
使用生成的同一份输入 IQ、真实 payload 与 CUDA 结果：

```bash
export VORTEX_OFFICIAL_ROOT="$out/model/profiles/rb4-mcs2"
bash validation/paired_pusch/run_workers.sh "$out/paired-rb4" "$out/paired-rb4-results" 4
python3 validation/paired_pusch/plot_curves.py \
  "$out/paired-rb4-results/summary.json" --out "$out/paired-rb4.png"
```

若在不同主机运行，应复制配对输入目录（包括配置、全部 NPZ 和 COMPLETE）。
统计脚本核对完整性，不能仅选择成功译码样本。其余工况的 RB、MCS、
信道参数与采样规模见完整报告。此批历史配对输入原始文件不随仓库分发，
逐 TB 统计、汇总与图表可在归档目录复查。
