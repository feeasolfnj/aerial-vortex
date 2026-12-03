# Initial publication snapshot validation — 2026-12-02

The public snapshot preserves the independently verified earlier implementation
and numerical records. To check the portability edits, the following cases
were rebuilt in separate output directories on the existing pinned Ubuntu
22.04 / Vortex installation. The original experimental results were not overwritten.

| Case | Backend | Observed verification |
|---|---|---|
| Native LDPC, BG1/Z224, one CB, 16 threads per block | SimX | 15,232 bits, 0 mismatching words, 0 syndrome violations, 102,454 modeled cycles |
| Same native LDPC case | RTLsim | 15,232 bits, 0 mismatching words, 0 syndrome violations, 102,374 modeled cycles |
| Official PUSCH notebook preflight, 50 RB / MCS2, BG2/Z256, one TX and two RX | SimX | All 13,312 codeword bits and complete resource grid match; Fused and Separable payload and CRC match |

Syntax checks: the shell scripts pass Bash parsing, 47 Python source files
pass Python AST parsing, and 133 historical JSON records pass JSON parsing.

These are publication smoke checks with the installed dependencies, not a new
validation of all 13 backends on a clean machine. For earlier broader tests
and their limitations, see [migration status](MIGRATION_STATUS.md).

## Guide fixture retest — 2026-12-03

Restored the three original positive HDF5 sidecar metadata files. The full
fixture converter verified all three positive files and the negative case in
a separate output directory. The main fixture's final 14,400-bit reference
matched the official MATLAB-model JSON from xsai-module-benchmark (0 errors).
With the existing native device binaries, both SimX and RTLsim then passed
all stages and the final actual TB output check. Resident cycle counts were
313,980 and 313,546 respectively (one core, four warps, four threads per warp,
one TB, 16-thread blocks, packed output). See [Chinese guide](BENCHMARK_GUIDE_CN.md).
