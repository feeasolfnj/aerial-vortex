#!/usr/bin/env python3
"""Plot empirical paired payload BER and TB BLER without hiding zero observations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summaries", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    reports = [json.loads(x.read_text()) for x in a.summaries]
    fig, axes = plt.subplots(len(reports), 2, figsize=(11, 3.9*len(reports)), squeeze=False,
                             layout="constrained")
    for r, report in enumerate(reports):
        c = report["config"]
        rows = sorted([x for x in report["rows"] if x["receiver"] == "Fused"], key=lambda x: x["snr_db"])
        x = np.array([t["snr_db"] for t in rows])
        for key, label, marker, color in (("cuda", "Aerial CUDA", "o", "#12649b"),
                                          ("vortex", "Vortex SimX", "s", "#dc7b21")):
            ber = [t[key+"_ber"] for t in rows]
            bler = np.array([t[key+"_bler"] for t in rows])
            axes[r,0].plot(x,ber,label=label,color=color,marker=marker)
            lo = np.array([t[key+"_bler_lo"] for t in rows])
            hi = np.array([t[key+"_bler_hi"] for t in rows])
            axes[r,1].errorbar(x,bler,yerr=[np.maximum(0,bler-lo),np.maximum(0,hi-bler)],
                              color=color,marker=marker,capsize=3,label=label)
        caption = f'{c["rb"]} RB, MCS {c["mcs"]}, {c["channel"]}, n={c["trials_per_snr"]}/point'
        for col, metric in enumerate(("Payload BER","Payload BLER (95% Wilson interval)")):
            ax=axes[r,col]
            ax.set_title(caption+"\n"+metric, fontsize=10)
            ax.set_xlabel("Es/N0 (dB)")
            ax.set_ylabel("Fraction")
            ax.set_xticks(x)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.25)
            ax.legend(fontsize=9)
    fig.suptitle("Paired PUSCH receiver comparison — identical quantized input IQ", fontsize=14)
    fig.savefig(a.out,dpi=200)


if __name__ == "__main__":
    main()
