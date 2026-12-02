# Aerial reference-signal transmit/receive port (CPU + Vortex)

Host Aerial source revision `4f65f97`, Vortex v3.0 (`7fe1936`), tested with SimX (2 cores, 4 warps/core, 32 threads/warp). No CUDA runtime or NVIDIA GPU was used. Upstream Aerial files are retained unchanged.

## What is implemented

- CSI-RS: one non-precoded NZP configuration per cell, 1–273 RB, all 18 source mapping rows, CDM1/2/4/8. The host reconstructs the original RE layout and the native Vortex modules generate Gold words, map symbols and compute receive cross-correlation/CDM despreading. On every row the device's complete grid and constant multi-port channel result were checked against an independent reference. Half-density geometry is also verified by host tests; its native-device cases were not separately swept.
- SRS: the official notebook's single-port, 272-RB, comb2, one-symbol, non-hopping profile, up to 32 receive antennas. Native Vortex implements ZC generation, mapping, cover removal, the original Aerial 24×24 wide/narrow MMSE matrices and delay correction, PRG averaging, and residual metrics. SRS coefficients come directly from `testVectors/cuPhyChEstCoeffs.h5`; the prepare script verifies the original FOCC and bandwidth table. Accumulation uses FP32, rather than emulating all original CUDA FP16 arithmetic.
- The actual installed `example_srs_tx_rx.ipynb` and `example_csi_rs_tx_rx.ipynb` cells 1–5 run with the new host adapter. The original configuration classes are loaded from their files. Cell0 CUDA imports are bound to the host/device adapter. Only original `channel_type="cdl"` is explicitly switched to `tdl` (TDL-C), since the CDL spatial model is not ported. CPU TDL is an independent Rayleigh sum-of-sinusoids adaptation using the original PDP and correct CFR axis order. Plot-only cell6 can optionally be run with `--plot`.
- Scope excludes precoding, multiple CSI resources/cells in one call, other SRS bandwidth/hopping/ports/comb layouts, complete original SRS L2 normalization and all original report fields. The full upstream C++ API is not replaced by this Python adapter.

## Actual official notebook results

| Notebook | Configuration | TX device cycles | RX device cycles | Result |
|---|---|---:|---:|---|
| SRS | 272 RB, comb2, 1 Tx/4 Rx, TDL-C, 40 dB | 901,782 | 1,674,709 | channel estimate `(136,4,1)`, calculation completed |
| CSI-RS | 273 RB, Row6, 8 Tx/2 Rx, TDL-C, 20 dB | 74,917 | 110,740 | channel estimate `(273,8,2)`, calculation completed |

SRS NMSE to the original notebook's plotted CFR locations was 0.10594 and CSI-RS NMSE to pilot-location CFR was 0.00518. These are single simulated channel realizations; not aggregate or CUDA-equivalence metrics. Independent full-grid/flat-channel and SRS filter-reference preflight passed. Logs end with `VORTEX_REFERENCE_SIGNALS_PASSED!`. Device cycles are sum of per-launch maximum per-core counter deltas; they exclude host clock, TDL model execution, and transfer time.

## Reproduce

```bash
cd $REPO_ROOT/aerial-vortex-reference-signals
bash build.sh
bash run.sh
```

`VORTEX_DRIVER=simx` is the default; setting `rtlsim` selects the other backend but this package's archived results are SimX. `run-simx.log`, `reference-signals-simx.json`, and `manifest.json` are copied from the WSL result folder `$HOME/vortex-reference-signals-20261125/`.
