# Vortex Aerial PUSCH frontend and transmit mapping (2026-11-25)

This extends the previously validated Aerial-based Vortex PUSCH receiver with device-side data scrambling, 16QAM, DMRS, frequency-domain channel, channel estimation and noise estimation. No NVIDIA GPU is used. The native Vortex modules are compiled for RV32IMAF and the Vortex SIMT extension. Aerial source commit `4f65f97`, Vortex v3.0 `7fe1936`.

## Scope

Fixed 50 RB allocated / 106 RB carrier, 30 kHz SCS, 13 symbols, BG1/Z352, MCS14 table0, 16QAM, 1Rx / 1 layer, type1 DMRS port0/CDM1, slots 0/DMRS symbols 0,5,10, scrambling ID 41, SCID0, RNTI1234. 6900 data RE and 27,600 rate-matched coded bits/LLRs. The frontend-only test starts from independently generated valid rate-matched bits; it produces the channel output and then recovers the 1,857-byte TB. The subsequent matched native encoder integration is documented in `../aerial-pusch-tx-encoder/README.md`. Static frequency-domain channel only: no FFT/IFFT, time-varying multipath, CFO, extra antenna, Polar or full original cuPHY API.

## Native kernels

| Stage | Implementation |
|---|---|
| Tx/Rx DMRS generation | 38.211 cinit and Gold32 lookup algorithm adapted from Aerial `ch_est/ch_est.cu` / `descrambling` |
| Data scrambling | XOR coded words with Gold32, same cinit as receiver descrambler |
| QAM and resource mapping | 16QAM normalized by sqrt(10), type1 port0 pilots in even subcarriers of DMRS symbols |
| Frequency-domain channel | native complex multiply plus uploaded deterministic I/Q noise, quantize FP16 |
| LS channel estimate | multiply received pilots by conjugate of independently generated reference pilots; average 3 DMRS snapshots for static-channel path |
| Frequency interpolation | Aerial legacy `windowedChEstNoDftSOfdmKernel` 4 input RB / 2 output RB, 24 pilot taps, exact `WFreq4`/`ShiftSeq4`/`UnShiftSeq4` coefficients from repository `testVectors/cuPhyChEstCoeffs.h5`, grid0 shift, middle/lower/upper edges and CDM1 scaling |
| Noise estimate | Aerial `pusch_noise_intf_est` SISO reduction of reconstructed-pilot residual power |
| Equalizer input | dynamic estimated inverse-noise variance replaces original fixed value, clamped to 3981.0717 for numerical safety; original standalone path retains its fixed-R behavior |

The front-end uses FP32 intermediate complex arithmetic and FP16 IQ representation. The original Aerial adaptive delay-shift, time interpolation, interference covariance across antennas and other precision variants are not fully ported. This is explicitly a fixed-profile specialization of the legacy frequency estimation path, not a claim of complete algorithm equivalence for all configurations. The static time averaging and noise-floor cap are explicit adaptations for the existing one-HEst receiver.

The receiver generates its own DMRS from configured IDs and slot; it does not use the transmitter pilot buffer. The true H is used only by the channel simulator and for error measurement, never uploaded as the receiver H estimate. The Vortex estimate and noise buffer feed the existing equalizer directly, and its LLR buffer feeds rate recovery directly through the same runtime/device. CPU reads are for correctness instrumentation only.

## Correctness

The references are generated independently on CPU with a Gold recurrence, scalar complex arithmetic, official filter table and FP64 matrix interpolation, plus independent CRC/GF(2) verification. Native TX pilot, scrambled words, grid and RX IQ are checked exactly. Channel/LS/noise and LLR numeric comparisons use declared floating-point tolerances; codeword, rate recovery from actual LLRs, all syndrome equations, and final TB bytes are checked. In the original fixed-R standalone symbol regression, numerical checks continue to pass.

| Scenario | Channel NMSE | Nominal noise variance | Estimated variance | Hard errors before decoding | Iteration CB0/CB1 | Payload byte error |
|---|---:|---:|---:|---:|---:|---:|
| Flat, noiseless | 6.114e-7 | 0 | 4.382e-7 | 0 | 1/1 | 0 |
| Static two-tap, noiseless | 6.092e-7 | 0 | 4.455e-7 | 0 | 1/1 | 0 |
| Static two-tap + 18 dB Es/N0 AWGN | 8.497e-4 | 0.0158489 | 0.0151501 | 56 | 2/2 | 0 |

For the 18 dB fixture, 56 of 27,600 received hard decisions are wrong before decoding (0.2029%), then all are recovered and both CB and TB CRC pass. Channel NMSE is -30.71 dB. Noise estimate is 4.41% below nominal injected variance; the residual is estimated using the same noisy pilots, so it is not claimed as an unbiased estimator. Noiseless variance residuals include pilot quantization/filter errors. This is a single deterministic vector per scenario, not a BLER curve.

## SimX results

2 cores × 4 warps × 32 threads, block size128, cycles measured using per-stage max per-core MPM deltas, excluding input generation, host transfers, and reference checks.

| Stage | Cycles (same on three scenarios) |
|---|---:|
| Tx DMRS | 15,995 |
| Tx data scrambling | 18,870 |
| Tx 16QAM resource mapping | 46,759 |
| Frequency-domain channel | 73,750 |
| Rx DMRS | 16,009 |
| Rx LS channel estimation | 6,029 |
| Rx WFreq4 interpolation | 23,056 |
| Rx noise estimation | 11,441 |
| Full frontend (Tx + channel + Rx frontend) | 211,909 |
| Rx channel estimation incl. pilot generation | 45,094 |
| Rx frontend incl. noise estimation | 56,535 |

| Complete test | Flat | Two-tap | Two-tap + 18 dB |
|---|---:|---:|---:|
| Rx symbol processing | 733,129 | 733,129 | 741,624 |
| Rate recovery + LDPC + CRC | 2,187,904 | 2,195,726 | 3,931,571 |
| Receive frontend + full Rx | 2,977,568 | 2,985,390 | 4,729,730 |
| Rate-matched bits to TB, incl. simulated channel | 3,132,942 | 3,140,764 | 4,885,104 |

These are modeled Vortex hardware cycles, not simulator wall-clock latency or FPGA clock-rate claims. The extra LDPC iteration dominates the 18 dB total increase.

The 18 dB front-end-only case also passed RTLsim, with the same 56 pre-decoder bit errors, two iterations per CB and zero payload errors. Device total (coded bits to TB) is 4,955,550 cycles versus SimX 4,885,104 cycles; the modeled difference is +1.44%. The receive-only totals are 4,795,135 and 4,729,730 respectively. The per-stage hardware logs are archived in `evidence/`.

## Reproduction

In WSL Ubuntu-22.04, from this directory:

```bash
bash sweep.sh simx 2 4 32 128
bash run.sh rtlsim link50-front-awgn18 2 4 32 128
```

Fixtures and modules are generated under `$HOME/vortex-aerial-frontend-20261125`; device logs and decoder references under `$HOME/vortex-aerial-decoder-20261125`. The original Aerial repository and NVIDIA GPU driver settings are unchanged. The newly matched Z352 encoder can drive this exact frontend using its `run.sh`; original Aerial API integration remains future work.
