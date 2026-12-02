# Aerial control/broadcast-channel native Vortex port

Source reference: installed Aerial `4f65f97`, Vortex v3.0 `7fe1936`. The library builds RISC-V/SIMT device kernels and a C++ host runtime on the existing Vortex runtime, with Python host configuration adapters. All archived tests use CPU + Vortex SimX (2 cores, 4 warps/core, 32 threads/warp). No NVIDIA CUDA runtime or GPU loaded. This is a separate backend, not an unmodified whole cuPHY/CP drop-in library.

## Transmit/receive coverage

| Pipeline | Source code used for reference | Tested coverage |
|---|---|---|
| PUCCH F0 RX | `pucch_F0_receiver` | 19 HARQ/SR hypotheses and DTX; 1–2 symbols, 2 Rx; group/frequency-hop examples |
| PUCCH F1 RX | `pucch_F1_receiver` | 11 symbol-length cases 4–14, OCC, original Wf/Wt/noise filtering, QAM decisions, DTX; no hops, up to 4 Rx in adapter |
| PUCCH F2 RX | `pucch_F2_front_end` | 1,2,3,4,5,7 RB, 1–2 symbols, W1–W4 including overlapping final block, MRC, descrambling, UCI decode |
| PUCCH F3 RX | `pucch_F3_front_end` | 1–4 RB, 4/5/8/10/14 symbols, 1–4 DMRS, QPSK and π/2-BPSK, W1–W4, equalization, IDFT, UCI decode; single non-hopping UCI |
| PRACH RX | `prach_receiver` | 139/839-tone unrestricted, explicit root reference, O-RAN guard/repetition layout, 256/1024 IFFT, PDP and detection |
| UCI Simplex/RM | `simplex_decoder`, `pucch_receiver/rm_decoder` | K=1..11, native soft decision; actual original RM codebook, reference decoder test |
| UCI Polar | `comp_cwTreeTypes`, `polar_encoder`, `polar_decoder`, official generated-vector method | N up to 1024, CRC6/CRC11, PC and weighted PC, puncture/shorten/repeat, channel interleave, SC/SCL 1/2/4/8, odd two-CB split |
| PDCCH TX | `pdcch/embed_pdcch_tf_signal`, `polar_encoder` | aggregation 1/4/8/16, noninterleaved and interleaved REG, one DCI; CRC24C/RNTI, DL Polar, Gold, DMRS and full grid |
| SSB/PBCH TX | `ss`, `cuphy_channels/ssb_tx`, `polar_encoder` | Lmax 4/8/64, host original PBCH payload assembly, native CRC24C/Polar/Gold/PSS/SSS/DMRS; full-grid verification |

Native kernels perform signals and decoding, not pre-recorded output playback. `prepare.py` extracts original coefficient/reliability/sequence/codebook tables from the installed source, and the test cases use independent NumPy references (matrix encoding, recursive LLR oracle, direct Gold recurrence, NumPy IFFT, and full-grid comparisons). The repository test-vector directory did not contain corresponding official HDF5 channel vectors. The test drivers are thus new synthetic/reference checks, not runs of unmodified official CUDA C++ executables.

The SCL decoder is a correctness-oriented alternate implementation (min-sum path metrics with CRC candidate selection); it does not yet replicate NVIDIA's parallel Fast-SSC implementation or its throughput. The PUCCH and PRACH implementations use FP32 arithmetic with original table values and host FP16 IQ rounding; they do not claim bit-exact parity with all CUDA half arithmetic, original DTX/DTX-confidence fields or all metrics. In particular, the short UCI block covers payload decoding, not the full cuPHY DTX/E-overflow/reporting contract. One UCI/resource is handled in each Python call.

The installed Aerial version has an explicit PUCCH format4 support TODO in `cuPHY-CP/scfl2adapter/lib/scf_5g_fapi/scf_5g_fapi_ul_validate.cpp`; it is not marked as ported. F3 frequency/group/sequence hopping and arbitrary partial W4 blocks are not included in this package. **2026-11-27 update:** multiplexed PUSCH UCI and representative dynamic CSI Part 2 control are implemented in the separate [`aerial-vortex-pusch-uci`](../aerial-vortex-pusch-uci/README.md) backend, reusing the Polar/RM/Simplex kernels here.

## Main files and reproduction

`kernel.cpp`: native stages. `host.cpp`: Vortex module, device/queue, buffer, launch and PMU support. `backend.py`, `polar.py`, `downlink.py`, `uci.py`: callable adapters. The original SDK and previous PUSCH/PDSCH library are not modified.

```bash
cd $REPO_ROOT/aerial-vortex-control
bash build.sh
bash run.sh control
bash run.sh polar
bash run.sh downlink
bash run.sh uci
bash run.sh f3
```

The WSL result root is `$HOME/vortex-control-20261125/`, and the original JSON/log files are copied alongside this README. All stage cycles are simulated Vortex device counter deltas, not host simulation time or physical FPGA timing. Each package is tested separately; full real-time multi-cell FAPI scheduling, CUDA graph replication, asynchronous I/O, production radio/driver, and universal API integration remain outside current validated coverage.
