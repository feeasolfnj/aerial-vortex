# Reproducing the migration experiments

## 1. Prerequisites

The archived experiments used Ubuntu 22.04 under WSL2, Vortex RV32, GNU C++,
Vortex LLVM/VOLT, the RISC-V cross toolchain and Python with NumPy and h5py.
Build Vortex following its pinned [upstream instructions](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/README.md).
Use matching toolchain v3.0.1; the repository does not contain prebuilt tools.

```bash
git clone https://github.com/feeasolfnj/aerial-vortex.git
cd aerial-vortex
export REPO_ROOT="$PWD"

git clone https://github.com/NVIDIA/aerial-cuda-accelerated-ran.git "$HOME/aerial-cuda-accelerated-ran"
git -C "$HOME/aerial-cuda-accelerated-ran" checkout 4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c
git clone --recursive https://github.com/vortexgpgpu/vortex.git "$HOME/vortex"
git -C "$HOME/vortex" checkout 7fe19369587c087f902c3e2bc2add612aa910a95
git -C "$HOME/vortex" submodule update --init --recursive

python3 -m venv "$HOME/aerial-vortex-python"
source "$HOME/aerial-vortex-python/bin/activate"
python3 -m pip install numpy h5py
```

Follow upstream dependency installation/build steps; the default scripts expect
the following layout (most major directories can be overridden):

| Environment variable | Historical/default location | Required contents |
|---|---|---|
| AERIAL_SDK | `$HOME/aerial-cuda-accelerated-ran` | Pinned upstream source and test vectors |
| VORTEX_ROOT | `$HOME/vortex` | Pinned source and RV32 `build/` with kernel library, generated headers, runtime |
| VORTEX_TOOLS | `$HOME/vortex-tools` | llvm-vortex, riscv32-gnu-toolchain, libc32, libcrt32 |
| VORTEX_RUNTIME | `$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime` | Matching Vortex runtime and simulator libraries |
| AERIAL_LDPC_OUT | `$HOME/vortex-aerial-ldpc-20261125` | Generated Z224 native test data/output |
| VORTEX_OFFICIAL_BASE | `$HOME/vortex-official-notebook-20261125` | Generated notebook profiles/output |

Build Vortex runtime for the requested topology before using scripts that select
2 cores / 4 warps / 32 threads, or run topology sweeps. For the newer standalone
backends that honor `VORTEX_RUNTIME`, point it to that matching runtime directory.
The historical scripts and performance sweeps expect topology-specific runtime
directories named `c<C>-w<W>-t<T>/runtime` under the sweep root.

Many cross-module scripts intentionally share generated output directories in
`$HOME`. Reproduce in a clean Linux account/workspace if you need to preserve
existing experiments. Module READMEs specify the expected assets and dependencies.

## 2. Native LDPC encoder smoke test

The following test generates its own independent GF(2) reference from the
upstream BG1/Z224 sparse matrix. It does not require a CUDA device, MATLAB,
HIP/PoCL, or the other module outputs.

```bash
cd "$REPO_ROOT"
bash aerial-ldpc/run_native.sh simx 1 8 0 16
bash aerial-ldpc/run_native.sh rtlsim 1 8 0 16
```

The HIP/PoCL alternative is historical and requires the additional chipStar and
PoCL toolchain/runtime. [LDPC documentation](aerial-ldpc/README.md) explains the
native and HIP paths.

For the full DLSCH encoder, the native LDPC assets must first be generated using
the default output layout above:

```bash
bash aerial-ldpc/full/run_full.sh simx seed20261022 packed
```

The bundled `fixtures/` directory contains deterministic HDF5 benchmark
vectors, including a deliberately corrupted negative reference. It contains
synthetic data, not captured radio traffic. See [fixture provenance](fixtures/README.md).

## 3. Official PUSCH notebook with Vortex

The upstream SDK must also have its original generated Gold LUT headers in
`build-pyaerial-x86/cuPHY/src/cuphy/LUTS/` and coefficient file
`testVectors/cuPhyChEstCoeffs.h5`. These are prepared by the upstream Aerial build
and are intentionally not duplicated here. If the upstream repository uses LFS,
fetch its required files according to the upstream README. The native backend
does not load CUDA runtime libraries.

```bash
cd "$REPO_ROOT/aerial-vortex-official-notebook"
bash build.sh 273 2
VORTEX_RB=273 VORTEX_MCS=2 bash run.sh --preflight-only
VORTEX_RB=273 VORTEX_MCS=2 bash run.sh --snr 0 20 --slots 1
```

The short smoke tests establish correctness for the tested configuration; they
do not establish a statistical BLER curve. The unchanged notebook's configuration
and simulation cells are executed using an adapted CPU channel simulation and
Vortex computation backend.

## 4. Other modules

See each [module directory](README.md#modules-and-verification) for its build,
run order, and explicit support boundaries. For FFT and measurement OAI
comparison, set `OAI_SOURCE`, `OAI_TOOLS_SOURCE` and `XSAI_BENCHMARK` to your
installed source trees. The cuPHY ABI subset additionally needs CUDA **type
headers** in its build output `cuda-headers/`, not CUDA hardware execution.

The published repository is a source and evidence snapshot. The numerical
results are from the earlier verified setup; script portability edits are checked
separately. Full clean-machine setup of every backend, statistical BLER parity,
production cuPHY/FAPI integration and real FPGA testing are outstanding.

## 5. Extended validation

For the supplementary microarchitecture counters, see the
[MPM and workload-alignment guide](validation/phy_mpm/README_CN.md).
The [paired PUSCH accuracy study](validation/paired_pusch/evidence-20261204/AERIAL_VORTEX_ACCURACY_REPORT_CN.md)
and [encoder profiling study](validation/ldpc_perf/REPORT_CN.md) document
their own test configuration, evidence and limitations.
