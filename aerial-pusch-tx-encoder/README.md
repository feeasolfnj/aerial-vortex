# Matched MCS14/Z352 PUSCH TB-to-TB native Vortex link

Date 2026-11-25. This is the first device-resident complete fixed-profile frequency-domain link prototype in this project. It is not a complete port of original Aerial/cuPHY runtime APIs or a real-time FPGA/base-station demo. No NVIDIA GPU is used.

## Method

The original 1,857-byte TB is the input. The four new native encoder kernels implement TB CRC24A with input bit packing, CB segmentation/CRC24B/filler, LDPC BG1/Z352, and RV0 rate matching/Qm4 interleaving. The exact BG1 graph is extracted from Aerial `nrLDPC.cuh` (same Htype3 main-parity structure as the existing Z224 port). Z352 has 11 packed 32-bit words per lifting column; use 16-lane tiles, 11 active lanes and two XOR accumulators. The block uses 2,992 bytes Vortex Local Memory. CRC shares the positional GF(2) chunk method already validated in the earlier encoding and decoding ports. Output packing interleaves four 8-bit windows to one 32-bit word; special handling for the one CB boundary and final partial word.

The same Vortex runtime queue and buffer link this native encoder to the new frontend (scrambling, 16QAM and DMRS) and SISO channel simulator. Receiver-side independently generated DMRS drives LS and Aerial WFreq4 interpolation and the inverse-noise estimate. The resulting estimated H and noise directly feed symbol processing; the actual LLRs then feed rate recovery, iterative LDPC decoder and CRC. The host uploads the original TB and simulation parameters only; it does not upload any intermediate expected codeword or LLR to the computing chain, and no main-memory copy of an intermediate is required for handoff. Per-stage reference downloads are validation probes only.

## Verification

- Independent GF(2) elimination/CRC references for the exact BG1 table verify every packed TB, CB, full codeword and rate-matched word.
- For the 18 dB two-tap AWGN SimX input: all encoder word errors are zero, all 56 wrong hard decisions are corrected within two iterations per CB, complete codeword and final 1,857-byte TB match exactly, both CB CRCs and TB CRC are zero.
- SimX flat/no-noise full-link regression also passes: all encoder words, rate recovery, decoded graph bits and payload bytes pass; one iteration per CB; total 3,206,673 cycles.
- RTLsim flat/no-noise full-link regression passes the same checks and returns success; all encoder words, 47,872 decoded graph bits, all CRCs and 1,857 final payload bytes are correct. Total 3,246,856 modeled cycles (+1.25% compared with SimX).
- Prior frontend-only test has independent no-noise and AWGN regression results in the adjacent `aerial-pusch-frontend` report. The decoder remains a FP32 normalized-min-sum adaptation, and channel estimation a static legacy 4RB/2RB specialization; not a bit-exact reimplementation of every original CUDA variant.

## SimX full-link performance (18 dB two-tap)

Native Vortex 2 cores x 4 warps x 32 threads, block=128, numerically verified cycle counts. All device stages are measured via per-stage max core MPM deltas. Host setup, copied reference checks and simulator wall-clock are excluded.

| Stage | Cycles |
|---|---:|
| TX TB CRC and bit packing | 12,028 |
| TX CB segmentation, CRC and fillers | 9,691 |
| TX LDPC encode | 44,756 |
| TX rate matching, interleaving, packing | 14,479 |
| TX encoder subtotal | 80,954 |
| TX DMRS, scrambling, QAM and mapping plus channel and receiver frontend | 212,057 |
| RX symbol processing | 736,977 |
| RX rate recovery, LDPC and CRC | 3,930,001 |
| **Full TB-to-TB** | **4,959,989** |

The 18 dB scenario requires two LDPC sweeps per CB. The simulated frequency-domain channel is included in full-link cycles, and noise vectors are prepared independently by CPU before timing. Hardware FPGA latency is not established.

| Full-link subflow | SimX flat | RTLsim flat | SimX two-tap + 18 dB |
|---|---:|---:|---:|
| TX encoding | 80,954 | 82,923 | 80,954 |
| Frontend including channel | 212,057 | 217,435 | 212,057 |
| Symbol processing | 728,482 | 748,370 | 736,977 |
| Rate recovery, LDPC, CRC | 2,185,180 | 2,198,128 | 3,930,001 |
| Total | **3,206,673** | **3,246,856** | **4,959,989** |

## Reproduction

In WSL Ubuntu-22.04:

```bash
bash run.sh simx link50-front-awgn18 2 4 32 128
bash run.sh simx link50-front-flat 2 4 32 128
bash run.sh rtlsim link50-front-flat 2 4 32 128
```

Archived raw logs and fixture metadata are in `evidence/`. Next development milestones: generalized MCS/RB/Zc/layers, time-domain waveform/FFT and channel models, original cuPHY-compatible backend and native Aerial setup/run calls, and multi-vector BLER. The original Aerial tree is untouched. Native RTL build uses existing simulator runtime; no FPGA programming has yet been performed.
