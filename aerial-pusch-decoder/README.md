# Aerial PUSCH receive chain — rate recovery, LDPC decoding, CRC on Vortex

Date: 2026-11-25. Vortex v3.0 commit `7fe1936`; Aerial commit `4f65f97`. No physical NVIDIA GPU is used. This is a standalone native Vortex adaptation, not a drop-in implementation of `libcuphy.so`.

## Scope and method

- Keep the existing five symbol-processing kernels and extend their descrambled LLR output with RV0 deinterleaving/rate recovery, layered normalized min-sum LDPC, CB CRC24B, per-CB data concatenation, TB CRC24A and final payload packing.
- The sparse BG1 dimensions, row edges and lifting offsets are extracted directly from Aerial `nrLDPC.cuh`. The floating-point decoder implements the min-sum min1/min2, sign parity and APP/C2V update idea (Aerial `ldpc2_min_sum_update_half_0.cuh` and related kernels), but uses FP32 and independently selected normalization 0.75, finite saturation, and parity early termination. It is **not** a numeric or performance-identical reproduction of NVIDIA's optimized FP16 variants.
- One Vortex block per code block, each lane handles one or more Z positions, synchronize at the end of each row. Both code blocks execute independently. Iteration cap=12. APP and edge messages are in device memory; no CPU decoder computes the tested payload.
- Punctured LLRs are zero, filler LLRs are known positive, received LLRs are deinterleaved and accumulated in RV0 circular sequence. CRC checks support a serial baseline and a parallel per-lane chunk remainder multiplied by a positional GF(2) factor and XOR-reduced in local memory. The host precomputes those factors from the block length only, not from the input bits; setup is outside the device-cycle measurement.
- The initial split host test exports the actual Vortex LLR buffer, then imports it into the decoder. The resident test uses one runtime/device/queue and directly passes the same Vortex buffer address from symbol kernel to rate recovery without main-memory or file handoff. The expected output is only used for checking, never uploaded as input in resident mode.

## Profiles

| Item | Historical regression | Matched PUSCH demo |
|---|---:|---:|
| MCS | 9 | 14/table0 |
| Qm | 2 | 4 |
| BG | 1 | 1 |
| Z | 224 | 352 |
| TBS bits | 9480 | 14856 |
| CB count | 2 | 2 |
| K' per CB | 4776 | 7464 |
| Filler per CB | 152 | 280 |
| E per CB | 7200 | 13800 |
| Total LLR | 14400 | 27600 |
| RV | 0 | 0 |

The PUSCH profile uses allocated 50 RB, 13 OFDM symbols, 1Rx/1Layer, 3 DMRS symbols, CDM1. The data RE count is 6900. The independent synthetic test vector uses R=553/1024, TBS=14856 by large-TBS quantization. It is not the earlier 50 RB OAI UL benchmark (that fixture had 30000 coded bits). The current PUSCH input uses a CPU-generated independent codeword and ideal frequency-domain transmission with precomputed H; no channel estimator or Vortex transmitter yet produces this input. Historical Z224 uses the existing Aerial-cross-checked coding fixture.

## Correctness (SimX)

Every run checks rate-recovered full APP input, every decoded full graph bit including punctured and unreceived bits, all syndrome equations independently on CPU, CB/TB CRCs, and final payload bytes.

| Input | Result |
|---|---|
| Z224 historical no-noise | 30,464 coded bits and 1,185 payload bytes match; both CBs 1 iteration |
| Z352 legal IQ (actual Vortex symbol output) | All 47,872 graph bits, 27,600 LLRs, and 1,857 payload bytes match; both CBs 1 iteration |
| Z352 20 deliberately flipped weak LLRs | All corrected; final CRC valid |
| Z352 coded-bit AWGN, Es/N0=2.5 dB | 835 initial hard-decision errors (3.03%); both CBs converge in 3 iterations, final payload and syndrome exact, 5,721,179 cycles |
| Z352 valid codeword with bad TB CRC | CB CRC and syndrome pass, TB CRC `0x864cfb` correctly rejects it |

## SimX cycle measurements

Same two-core, four-Warp/core, 32-thread/Warp, block 128 configuration. Modeled cycles are max per-core delta per stage, then sum, excluding host transfer, input generation, result checks and simulator wall-time.

| Stage | Z224 serial CRC | Z224 parallel CRC | Z352 serial CRC | Z352 parallel CRC |
|---|---:|---:|---:|---:|
| Rate recovery | 122474 | 122474 | 202095 | 202095 |
| LDPC decode | 1259777 | 1259777 | 1956678 | 1956678 |
| CB CRC + merge | 648892 | 17841 | 1017647 | 29187 |
| TB CRC + pack | 1268996 | 18680 | 1985519 | 26087 |
| Total | 3300139 | 1418772 | 5161939 | 2214047 |

Z352 CRC sum falls from 3,003,166 to 55,274 cycles (98.16% reduction); total decoder flow falls 57.11%. Separate device-resident PUSCH run measures 745,432 symbol cycles + 2,211,647 decoder cycles = 2,957,079 cycles from IQ and precomputed H to final TB. All comparisons use one modeled instance, not real hardware latency. No FPGA working frequency is established, and the original Aerial GPU decoder precision/configuration differs.

## Device-resident integrated receiver: SimX and RTLsim

| Stage | SimX cycles | RTLsim cycles |
|---|---:|---:|
| Output clear | 50818 | 50835 |
| Equalizer coefficients | 7835 | 7423 |
| Equalize and LLR | 418599 | 439743 |
| LLR layout and conversion | 93169 | 101314 |
| Gold descramble | 175011 | 178385 |
| Rate recovery | 201739 | 202449 |
| LDPC decode | 1954490 | 1963360 |
| CB CRC and merge | 29187 | 28988 |
| TB CRC and pack | 26231 | 26116 |
| **Total** | **2957079** | **2998613** |

Both backends report exactly 27,600 LLRs, 47,872 graph bits and 1,857 payload bytes matching their independent references, no syndrome violations, and both CB/TB CRCs valid. RTLsim modeled cycle total is 1.40% higher than SimX. The RTL executable reported `PASSED! errors=0` and all checks before returning; the surrounding shell script was edited during its run and subsequently reported an EOF parse error. The final script was independently checked with `bash -n` and passed. The raw device log is preserved.

## Reproduction

In WSL Ubuntu-22.04, from this directory:

```bash
bash run_link.sh simx 2 4 32 128
bash run_resident.sh simx 2 4 32 128
bash run_resident.sh rtlsim 2 4 32 128
bash sweep.sh simx 2 4 32 128
# Reproduce the serial CRC comparison:
VORTEX_DEC_CRC_MODE=serial bash run.sh simx z224 2 4 32 128
```

Generated vectors and raw logs: `$HOME/vortex-aerial-decoder-20261125`. Archived logs and fixture parameters are stored in `evidence/`. The receiver still needs real DMRS channel estimation/noise estimation, a matched Vortex TX chain, broader parameter coverage, BLER evaluation, and integration with original Aerial cuPHY APIs. Do not describe this prototype as a complete Aerial deployment.
