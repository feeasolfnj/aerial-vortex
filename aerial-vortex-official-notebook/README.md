# Aerial official PUSCH notebook — CPU + Vortex (2026-11-25)

## Extended configuration backend (latest)

2026-11-26: optional resident measurement stages 15–16 added, for Aerial RSSI, RSRP and pre/post-EQ SINR. Enable with `VORTEX_ENABLE_MEASUREMENT=1` after rebuilding. The original 15 computation stages remain unchanged in scope; measurement cycles and full RX cycles are reported separately. Default 273RB/MCS2 20 dB notebook passed both receivers with all measurement outputs checked against independent reference derived from actual device H/noise. See `../aerial-vortex-measurement/README.md` and `evidence/rb273-mcs2/notebook-measurement-simx-1slots.json`. Earlier timing evidence is preserved.

The original 50-RB evidence below is retained. The implementation now generates a compile-time profile from the actual upstream `get_mcs`, `get_tb_size`, base graph and lifting-size functions. It is no longer hard-coded to BG2/Z256. `build.sh RB MCS` produces a separate backend under `profiles/rb<...>-mcs<...>`; previous binaries/results are not overwritten by building another profile.

Supported profile generator: RB 4–273; MCS table 0, indices 0–28; one layer/one TX/two RX; 12 symbols starting at 2; DMRS at 2, CDM2, start PRB0. The generated TBS and equal-sized CB segmentation must satisfy the explicit constraints from `profile.py`. It selects the original WFreq4 or WFreq matrices depending on RB geometry (1–3 RB Small filter not implemented). The 15 device stages compute CRC16/24A and CB CRC24B, packed LDPC BG1/BG2 cyclic parity, RV-dependent rate matching/interleaving, original QAM lookup (QPSK, 16-QAM, 64-QAM), pilot and grid generation, reception, original filter, noise and diagonal-noise weighted single-layer max-log LLR, descrambling, rate recovery, normalized-min-sum decode, CB CRC/TB reconstruction. The four parity-column expressions are derived from the real sparse graph; independent preflight solves GF(2) equations and checks the full syndrome. The two native receiver entry points use isolated HARQ buffers, with explicit `ndi=1` reset/new TB rather than an automatic toggle or full HARQ scheduler; RV0..3 use the full circular buffer (no LBRM).

### Verified configuration progression

| RB / MCS | Modulation | BG / Zc | CB | TBS bits | Validation |
|---|---|---|---:|---:|---|
| 50 / 2 | QPSK | BG2 / 256 | 1 | 2472 | Full packed codeword/grid and both RX preflight |
| 51 / 9 | QPSK | BG1 / 208 | 2 | 8968 | Non-word-aligned Zc, full packed codeword/grid and both RX preflight |
| 273 / 2 | QPSK | BG2 / 352 | 4 | 13576 | Original default physical parameters; notebook at 0 and 20 dB, both RX paths |
| 48 / 14 | 16-QAM | BG1 / 320 | 2 | 13576 | WFreq 8-input-RB path; notebook 30 dB, both RX paths |
| 25 / 20 | 64-QAM | BG1 / 256 | 2 | 11016 | WFreq4 odd RB edge; notebook 30 dB, both RX paths |
| 127 / 14 | 16-QAM | BG1 / 352 | 5 | 35856 | Unequal E: 13,408 bits for CB0; 13,412 for each of CB1–4; full codeword/grid and both RX paths |

For every listed configuration, packed codeword and full 14×3276 IQ grid agree exactly with independent references; both RX paths recover the full TB in noiseless preflight. Results of the brief notebook simulations all have zero TB errors and zero CRC failures, not statistically sufficient BLER measurements. For 273 RB the original notebook's `num_prbs`, `mcs_index` and physical configuration are unchanged, only the SNR sweep and slot count are reduced. CUDA is not loaded. `evidence/` preserves prior successful versions, including original and extended profile logs.

| Profile / SNR | TX cycles/TB | Fused RX cycles/TB | Separable RX cycles/TB |
|---|---:|---:|---:|
| 273/2, 0 dB | 2,172,037 | 7,018,978 | 7,018,946 |
| 273/2, 20 dB | 2,172,029 | 4,860,965 | 4,860,933 |
| 48/14, 30 dB | 1,799,006 | 3,781,762 | 3,781,727 |
| 25/20, 30 dB | 1,496,044 | 2,826,644 | 2,826,657 |

These cycles come from the corresponding pre-HARQ profile artifacts; do not treat them as timings of later revisions or physical GPU wall time. The different workloads and SNR are not same-condition comparisons. Per-stage values in `evidence/<profile>/notebook-simx-1slots.json`.

### RV and HARQ correctness

The BG2/Z256 one-CB (50 RB/MCS2) and BG1/Z208 two-CB (51 RB/MCS9) tests transmit each RV0, RV1, RV2 and RV3. Every generated full codeword and IQ grid equals its independent uncompressed circular-buffer reference. For each profile a noisy sequence of RV0, RV2, RV3, RV1 is combined in device memory, then a new-data RV0 resets the state. All five receptions per profile have CRC and payload errors 0. Every soft buffer entry matches the independent reference exactly (maximum absolute error 0), including reset. An uninitialized retransmission and unreadable second bank are rejected. The 51 RB case shows growing observed soft positions from 13,576 after RV0 to 27,456 after all four RVs. These are single-TB synthetic tests, not a statistical HARQ link-quality claim.

The 127 RB case additionally exercised the partial final SIMT word. The first run exposed incorrect resource mapping in the last partial warp, fixed by using a uniform 32-bit loop with explicit padding mask. Full grid and decoded TB then matched the independent reference. Final preflight also checks every noiseless descrambled LLR sign before LDPC to detect otherwise correctable bit-processing errors.

**Final regression:** all six profiles rebuilt and passed (`VORTEX_ALL_PROFILES_PASSED!`); all packed codewords, complete grids, descrambled LLR signs, both receiver payloads and CRCs matched. The final HARQ reruns for both BGs also passed. Each final profile's log, manifest, and generated header are archived under `evidence/<profile>/final-*`, leaving earlier benchmark measurements intact.

### Rebuild and run

```bash
bash build.sh 273 2
VORTEX_RB=273 VORTEX_MCS=2 VORTEX_CP_POLL_TIMEOUT_S=90 bash run.sh --snr 0 20 --slots 1
bash build.sh 48 14
VORTEX_RB=48 VORTEX_MCS=14 bash run.sh --snr 30 --slots 1
bash build.sh 50 2
VORTEX_RB=50 VORTEX_MCS=2 bash run.sh --harq-test
bash regress_profiles.sh
```

The static profile is regenerated for the selected RB/MCS; re-build when source has changed. Generalized multi-user/multi-layer, Small filter, MCS tables 1/2, dynamic delay estimate, multiple DMRS, start PRB, full HARQ scheduling, UCI multiplexing and native production API integration remain future work. `test_harq.py` explicitly validates circular-buffer RV mapping, soft accumulation and buffer reset, not a whole MAC HARQ protocol.

## Historical 50-RB implementation and evidence

This is a bounded, native Vortex backend for Aerial's `pyaerial/notebooks/example_pusch_simulation.ipynb`, not a general CUDA compatibility layer. It loads the actual notebook from the installed Aerial repository. It preserves its parameter definitions except the experiment overrides, loads its original configuration classes and TB-size utilities, and executes code cells 2–5 (zero-based) directly from the notebook file. The CUDA import cell is replaced with the backend binding, NumPy, headless monitor and a monotonic host clock. The upstream notebook is not edited.

## Validated specialization

| Parameter | Value |
|---|---|
| Aerial revision | `4f65f97` |
| Notebook SHA-256 | `60403fd7afc7ced8fec5fbb204f67068e9e412c6e9a9d57662f034ecb1423cac` |
| Vortex device model | SimX, 2 cores, 4 warps/core, 32 threads/warp |
| Carrier / allocated RB | 273 / 50 |
| Numerology | 1 (30 kHz) |
| TX / RX / layers | 1 / 2 / 1 |
| MCS / modulation | 2 / QPSK (table 0) |
| PUSCH symbols / DMRS | 12, starting at symbol 2; one DMRS at symbol 2, CDM groups without data = 2 |
| TB / code block | 2472 payload bits, CRC16, BG2/Zc256, one code block, 72 filler bits |
| Rate matching | RV0, G=13200, usable circular sequence 12728 bits, 472 repetitions |
| Fading channel | TDL-A 23 taps, 30 ns delay spread, additive white Gaussian noise |

## Execution boundary

- CPU: original notebook configuration and BLER loop, random TB generation, CPU TDL-A adaptation, transfers and launch orchestration.
- Vortex: 13 native device modules covering CRC, LDPC encode, rate match, scramble, QPSK and grid generation; DMRS, LS/frequency interpolation, noise estimate, two-antenna QPSK soft detection, descramble, rate recovery, layered normalized min-sum decode, hard decisions and CRC.
- The CPU TDL-A implementation uses Aerial's published-in-source 23-tap delay-power table and AWGN variance, with a separate sum-of-sinusoids fading generator. It is not identical to the CUDA channel generator.
- The Fused and Separable factory interfaces remain available, but share the same native kernels. They differ in how the host invokes stage groups, not in independently ported original fused and separable CUDA kernel sequences.
- The decoder is a native FP32 layered normalized min-sum implementation. Passing an independent encode vector and a closed-loop smoke test does not establish full numerical equivalence to all original CUDA algorithms or statistical BLER parity.
- `/proc/self/maps` is checked to confirm no `libcuda.so` or `libcudart.so` is loaded and the Vortex runtime is loaded.

## Reproduce in the installed WSL workspace

```bash
cd $REPO_ROOT/aerial-vortex-official-notebook
bash build.sh
bash run.sh --preflight-only
bash run.sh --snr -8 -4 0 10 20 --slots 2
```

Preflight tests the full 13,312-bit codeword and transmit grid against an independently generated GF(2)/Gold reference, and both receiver entry points against the exact original payload on a noiseless two-antenna grid. The subsequent scan uses the original notebook's random TB and BLER loop. Two slots per SNR are only a closed-loop smoke test, not a sufficiently sampled BLER curve. SimX device cycles are the sum of per-launch maximum per-core cycle counter changes; they exclude host channel simulation and simulator wall-clock overhead. Do not equate the counter directly with elapsed time at any physical GPU frequency.

Results are produced in WSL at `$HOME/vortex-official-notebook-20261125/`, with the per-slot stage cycles, syndrome, CRC and BLER rows in `notebook-simx-2slots.json`.

## Observed result

The notebook completed all five SNR values and returned `OFFICIAL_NOTEBOOK_VORTEX_PASSED!`. Two distinct TBs per SNR, each processed by both receiver entry points, were evaluated. Both paths produced identical decoded bytes and CRCs for every slot. Mean cycles below are per TB, per receiver invocation, not the sum of both paths.

| SNR (dB) | TB errors / trials (each entry) | BLER | TX cycles | RX cycles | Decoder iterations |
|---:|---:|---:|---:|---:|---:|
| -8 | 2/2 | 1.0 | 253911.5 | 9028694.5 | 12 |
| -4 | 1/2 | 0.5 | 254251.5 | 6492332.5 | 8.5 |
| 0 | 0/2 | 0.0 | 254222 | 2189160 | 2.5 |
| 10 | 0/2 | 0.0 | 253927 | 1149165.5 | 1 |
| 20 | 0/2 | 0.0 | 254109.5 | 1139808 | 1 |

The run's monotonic host-clock mean RX latency (including software simulator overhead) was 8.371 s for Fused and 8.295 s for Separable over the five different SNRs. These elapsed times are not expected physical accelerator latencies. The JSON and log copied alongside this README contain the raw evidence.
