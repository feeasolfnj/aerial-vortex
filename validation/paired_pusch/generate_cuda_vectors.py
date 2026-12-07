#!/usr/bin/env python3
"""Execute the upstream pyAerial TX / fading channel / RX on identical saved IQ.

These are new, upstream-CUDA-generated paired fixtures, not NVIDIA's private
CI HDF5 corpus. Retain ground-truth payload and actual CUDA decoded payloads.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path


def setup(sdk, rb, mcs, delay, spread, speed):
    nb = sdk / "pyaerial/notebooks/example_pusch_simulation.ipynb"
    cells = ["".join(c["source"]) for c in json.loads(nb.read_text())["cells"]
             if c["cell_type"] == "code"]
    ns = {"__name__": "__main__"}
    overrides = {"num_prbs": rb, "mcs_index": mcs, "delay_profile": delay,
                 "delay_spread": spread, "speed": speed}
    for i, cell in enumerate(cells[:4]):
        cell = "\n".join(x for x in cell.splitlines()
                         if not x.startswith("%") and x != "from simulation_monitor import SimulationMonitor")
        if i == 1:
            for name, val in overrides.items():
                cell, n = re.subn(rf"(?m)^{name}\s*=.*$", f"{name} = {val!r}", cell)
                if n != 1:
                    raise ValueError(f"missing upstream configuration: {name}")
        exec(compile(cell, str(nb) + f":cell{i}", "exec"), ns)
    assert set(ns["pipelines"]) == {"Fused", "Separable"}
    return ns, hashlib.sha256(nb.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rb", type=int, required=True)
    p.add_argument("--mcs", type=int, required=True)
    p.add_argument("--snr", type=float, nargs="+", required=True)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--delay-profile", choices=list("ABCDE"), default="A")
    p.add_argument("--delay-spread", type=float, default=30.0)
    p.add_argument("--speed", type=float, default=0.8333)
    p.add_argument("--both", action="store_true", help="also evaluate official separable path")
    a = p.parse_args()
    if a.trials < 1 or len(set(a.snr)) != len(a.snr):
        p.error("positive trials and unique SNR points required")
    a.out.mkdir(parents=True, exist_ok=False)
    ns, digest = setup(a.sdk, a.rb, a.mcs, a.delay_profile, a.delay_spread, a.speed)
    np, cp = ns["np"], ns["cp"]
    np.random.seed(a.seed)
    cp.random.seed(a.seed)
    sync = cp.cuda.runtime.deviceSynchronize

    def cpu(x):
        return cp.asnumpy(x) if isinstance(x, cp.ndarray) else np.asarray(x)

    meta = dict(rb=a.rb, mcs=a.mcs, tbs_bits=int(ns["tb_size"]), qam=int(ns["mod_order"]),
                rx=2, tx=1, layers=1, start_rb=0, start_symbol=2, symbols=12, dmrs_symbol=2,
                rnti=int(ns["rnti"]), data_id=int(ns["data_scid"]), dmrs_id=int(ns["dmrs_scrm_id"]),
                scid=int(ns["scid"]), snr_db=a.snr, trials_per_snr=a.trials, seed=a.seed,
                channel=f"official CUDA TDL-{a.delay_profile}", delay_spread_ns=a.delay_spread, speed_mps=a.speed,
                notebook_sha256=digest, cuda_gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                receiver_modes=["Fused", "Separable"] if a.both else ["Fused"],
                iq_format="same full carrier quantized FP16 I/Q then promoted to complex64 for both receivers")
    (a.out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("CONFIG " + json.dumps(meta), flush=True)
    for si, snr in enumerate(a.snr):
        for t in range(a.trials):
            ns["channel"].reset()
            slot = t % int(ns["num_slots_per_frame"])
            tb = np.ascontiguousarray(ns["random_tb"](
                mod_order=ns["mod_order"], code_rate=ns["code_rate"], dmrs_syms=ns["dmrs_syms"],
                num_prbs=ns["num_prbs"], start_sym=ns["start_sym"], num_symbols=ns["num_symbols"],
                num_layers=ns["layers"]), dtype=np.uint8)
            assert tb.size * 8 == meta["tbs_bits"]
            tx = ns["tx_pipeline"](slot=slot, tb_inputs=[cp.array(tb, dtype=cp.uint8, order="F")],
                                   config=[ns["pdsch_config"]])
            rx = cpu(ns["apply_channel"](tx, snr, t))
            assert rx.shape == (3276, 14, 2)
            iq = np.stack((rx.real, rx.imag), axis=-1).astype(np.float16)
            # Explicitly round before BOTH paths. Vortex consumes this precision.
            quantized = iq[..., 0].astype(np.float32) + 1j * iq[..., 1].astype(np.float32)
            gpu_iq = cp.array(quantized, dtype=cp.complex64, order="F")
            fields = dict(payload=tb, iq=iq, slot=np.uint32(slot), snr=np.float64(snr),
                          tx_active=cpu(tx)[:a.rb*12].astype(np.complex64))
            for name in meta["receiver_modes"]:
                crc, decoded = ns["pipelines"][name](slot=slot, rx_slot=gpu_iq,
                                                     config=ns["pusch_configs"])
                sync()
                out = np.ascontiguousarray(cpu(decoded[0]), dtype=np.uint8)
                assert out.shape == tb.shape
                fields[name.lower() + "_payload"] = out
                fields[name.lower() + "_crc"] = np.asarray(cpu(crc)).reshape(-1)[0]
            f = a.out / f"s{si:03d}_t{t:05d}.npz"
            np.savez(f, **fields)
            if (t+1) % 10 == 0 or t+1 == a.trials:
                print(f"CUDA_VECTORS snr={snr} completed={t+1}/{a.trials}", flush=True)
    (a.out / "COMPLETE").write_text(str(a.trials * len(a.snr)) + "\n")


if __name__ == "__main__":
    main()
