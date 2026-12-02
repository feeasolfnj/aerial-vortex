# Aerial LDPC on Vortex — BG1/Zc224 proof of concept

Date: 2026-11-25. Aerial source commit `4f65f97`; Vortex v3.0 commit `7fe1936`, prebuilt toolchain tag `v3.0.1`.

Scope: one LDPC code-block encoder kernel, not the complete TB encoding pipeline, cuPHY API, or end-to-end Aerial. No physical GPU is needed. The HIP path explicitly selects the Vortex OpenCL ICD and rejects other device names. The native path selects the Vortex simulator runtime.

## Implementation

- `ldpc_port.cpp` adapts Aerial `cuPHY/src/cuphy/error_correction/ldpc_encode.cu`: 32-bit packed cyclic shifts, 8-thread row tiles, two accumulators, the four main parity equations (BG1, iLS=3, Htype=3), remaining parity rows, and optional two-column puncturing. Cooperative groups and CUDA warp sync are replaced by uniform block barriers. The matrix table is read directly from Aerial's `nrLDPC.cuh`.
- `generate_vectors.py` extracts the exact 46-row, 316-edge sparse table and produces 17 deterministic code blocks and independent references via GF(2) elimination and full syndrome verification. It does not execute a CUDA implementation.
- HIP uses per-code-block global scratch because both static and dynamic HIP shared memory caused PoCL's `processKernels` to generate invalid LLVM GEP address spaces. This is a compatibility path, not a faithful reproduction of shared-memory performance.
- `run_native.sh` builds exactly the same arithmetic in Vortex's native SIMT kernel with 1,904 bytes of on-chip local memory per block, bypassing the HIP lowering limitation; `native_host.cpp` uses the native runtime.

## Reproduction

Run from the installed Ubuntu-22.04 WSL distribution. Scripts contain the absolute installation paths for this computer. A one-block random-input run is:

```bash
bash $REPO_ROOT/aerial-ldpc/run.sh simx 1 8 0 16
bash $REPO_ROOT/aerial-ldpc/run_native.sh simx 1 8 0 16
```

Arguments after backend: number of code blocks, input offset, puncture flag, threads per block. Replace `simx` by `rtlsim` for the RTL simulator; use `17 0 0 16` or `17 0 1 16` to cover all test cases. The simulator drivers were built with the default 1 cluster / 1 core / 4 warps / 4 actual threads per warp.

Results and generated binaries: `$HOME/vortex-aerial-ldpc-20261125`. Official HIP smoke-test logs: `$HOME/vortex-local-20261125-results/hip-vecadd.log` and `hip-sgemm.log`.

## Results

| Workload | HIP/SimX | HIP/RTLsim | Native/SimX | Native/RTLsim |
|---|---:|---:|---:|---:|
| 1 random code block, full output | 128413 | 128195 | 102454 | 102374 |
| 17 code blocks, full output | 2041033 | 2044895 | 1728530 | 1728088 |
| 17 code blocks, punctured output | 2039376 | 2041555 | 1729559 | 1729036 |

Table units: modeled Vortex hardware cycles per entire tested batch, not the host CPU elapsed time. All 12 workload/backend/path combinations passed word-for-word comparison and had zero syndrome violations. The full-output test compares 258,944 bits; the punctured-output test compares 251,328 bits. One CB contains 4,928 input bits, 15,232 full output bits or 14,784 punctured output bits. No MCS/TB CRC/segmentation/rate matching is included at this kernel-only stage.
