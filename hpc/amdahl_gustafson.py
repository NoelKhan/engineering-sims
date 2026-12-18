"""Amdahl's and Gustafson's laws of parallel speedup.

If a fraction f of a program's run time can run in parallel, p processors give
Amdahl's speedup S = 1 / ((1 - f) + f / p), which can never exceed 1 / (1 - f):
a 95 % parallel program tops out at 20x however many cores it gets. Gustafson
looked at it the other way: if the problem grows with the machine so that the
run time stays fixed, the scaled speedup is S = p - s (p - 1) for a serial
fraction s of the parallel run, which keeps growing with p. Strong scaling
follows Amdahl, weak scaling follows Gustafson.

Source: hpc-mastery/01-parallel-computing/hpc_parallel_analysis.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def amdahl(p, f_parallel):
    return 1.0 / ((1.0 - f_parallel) + f_parallel / np.asarray(p, float))


def gustafson(p, s_serial):
    p = np.asarray(p, float)
    return p - s_serial * (p - 1.0)


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    p = np.logspace(0, 13, 14, base=2)
    fig, ax = plt.subplots(figsize=(7, 4))
    for f in (0.5, 0.9, 0.95, 0.99):
        ax.loglog(p, amdahl(p, f), "o-", ms=3, label=f"Amdahl, {f:.0%} parallel (limit {1 / (1 - f):.0f}x)")
    ax.loglog(p, gustafson(p, 0.05), "k--", label="Gustafson, 5% serial")
    ax.loglog(p, p, ":", color="0.5", label="ideal")
    for f in (0.95,):
        print(f"Amdahl f={f}: p=8 -> {amdahl(8, f):.3f}x, p=1024 -> {amdahl(1024, f):.2f}x, limit {1 / (1 - f):.0f}x")
    print(f"Gustafson s=0.05: p=1024 -> {gustafson(1024, 0.05):.1f}x")
    ax.set(xlabel="processors", ylabel="speedup", title="Strong scaling (Amdahl) vs weak scaling (Gustafson)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "amdahl_gustafson.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
