# Vortex encoding resource scaling, 2026-11-25

## Method

The fixed MCS9/BG1/Zc224/C=2/A=9480/G=14400 profile and packed-rate-matching path from `README.md` are unchanged. The original 16-thread CTA kernels are retained; larger CTAs use the same algorithms compiled for 32, 64, 128 or 256 threads, with CRC suffix factors generated for the matching chunk partition. The LDPC device binary is unchanged. The 16-TB batch rotates the three independently referenced payloads. Single-TB runs use seed 20261022. Five outputs plus the final resident rerun are verified bit-for-bit for every test.

Models are built separately under `$HOME/vortex-aerial-sweep-20261125`, leaving the default simulator and NVIDIA Aerial installation intact. Each run verifies its core, warp and lane count via Vortex device capabilities. SimX: 13 hardware configurations, 42 passed workload/CTA combinations. RTLsim: four representative configurations, each passed single-TB verification.

The primary metric is the **sum over the five dependent kernels of maximum per-core MPM cycle-counter deltas**, using the same per-kernel max-core convention as Vortex's performance report. Divide the batch result by TB count for amortized cycles/TB. Do not use the maximum of cumulative per-core active cycles across the entire sequence: in multi-core RTLsim, different cores can execute different kernels, causing an underestimate. The resident rerun is checked independently and its maximum cumulative counter is retained only as a diagnostic. Idle counter checks were zero. Neither metric includes host simulator execution overhead, memory-copy wall time or simulation compilation.

## Core scaling (4 warps/core, 4 lanes/warp, 16 threads/CTA)

| Cores | 1 TB, cycles | 16 TB averaged, cycles/TB | 16 TB speedup |
|---:|---:|---:|---:|
| 1 | 314086 | 311198.1 | 1.000 |
| 2 | 185989 | 156603.0 | 1.987 |
| 4 | 185704 | 80028.3 | 3.889 |
| 8 | 185418 | 42813.4 | 7.269 |
| 16 | 185714 | 26257.9 | 11.852 |

## Warp/lane scaling (2 cores, CTA sized to hardware contexts/core)

| Warps/core | Lanes/warp | Threads/CTA | 1 TB cycles | 16 TB cycles/TB |
|---:|---:|---:|---:|---:|
| 4 | 4 | 16 | 185989 | 156603.0 |
| 8 | 4 | 32 | 144462 | 117428.4 |
| 16 | 4 | 64 | 174042 | 140518.5 |
| 4 | 8 | 32 | 105600 | 86401.6 |
| 4 | 16 | 64 | 75864 | 58315.2 |
| 4 | 32 | 128 | 54912 | 40553.9 |
| 8 | 32 | 256 | 66160 | 48835.8 |

Best tested latency: 2/4/32 and 128 threads/CTA, 54912 cycles/TB (5.720x vs default). RTLsim: 55429 cycles, 0.94% above SimX. Best tested 16-TB throughput: 8/4/32 with 16 threads/CTA, 15416.9 cycles/TB (20.185x vs default). Both are configuration-specific results, not a theoretical optimum. In the latter configuration, 128-thread CTAs yield 16364.5 cycles/TB but much lower single-TB latency (54941 versus 197547).

The default issue width remains one warp instruction per cycle for the examined warp counts (up to 16). Increasing warp count primarily changes scheduling/occupancy; widening the warp increases the modeled ALU/LSU lane count. Larger blocks are not always best: fixed 16-thread blocks allow more independent CTAs for batch throughput. No claims about FPGA resource cost, physical frequency, or true real-time latency are made by the simulation.

## Reproduce

In Ubuntu-22.04 WSL:

```bash
bash $REPO_ROOT/aerial-ldpc/full/run_sweep.sh
bash $REPO_ROOT/aerial-ldpc/full/run_extra_sweep.sh
python3 $REPO_ROOT/aerial-ldpc/full/summarize_sweep.py $HOME/vortex-aerial-sweep-20261125
```

The best wide-warp RTLsim cross-check was additionally built with `CONFIGS="-DVX_CFG_NUM_CORES=2 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_NUM_THREADS=32"`, targeting the same isolated runtime as the SimX run, then executed with the identical kernel and reference inputs.

Raw logs and isolated simulator libraries: `$HOME/vortex-aerial-sweep-20261125`. Complete exported results: `sweep-summary.csv`, `sweep-summary.json` in this source directory.
