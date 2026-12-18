"""Roofline model.

A kernel's arithmetic intensity I is the floating-point operations it does per
byte moved from memory. The roofline says its attainable performance is
min(peak FLOP/s, I x memory bandwidth): below the ridge point
I = peak / bandwidth it is memory-bound and faster arithmetic does not help;
above it, it is compute-bound. The machine here is a made-up example
(1 TFLOP/s, 100 GB/s, ridge at 10 FLOP/byte), not a measurement; the kernels
use textbook intensities for double precision: STREAM triad 2 flops per
24 bytes, dot product 2 per 16, a 7-point stencil with perfect cache reuse
8 per 16, and a large blocked matrix multiply n / 12 for n = 1024.

Source: hpc-mastery/01-parallel-computing/hpc_parallel_analysis.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PEAK_GFLOPS, BW_GBS = 1000.0, 100.0
KERNELS = {
    "STREAM triad": 2 / 24,
    "dot product": 2 / 16,
    "7-point stencil": 8 / 16,
    "DGEMM n=1024": 1024 / 12,
}


def attainable(intensity, peak=PEAK_GFLOPS, bw=BW_GBS):
    return np.minimum(peak, np.asarray(intensity, float) * bw)


def ridge_point(peak=PEAK_GFLOPS, bw=BW_GBS):
    return peak / bw


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    ai = np.logspace(-2, 3, 400)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(ai, attainable(ai), "k", label="roofline")
    for name, i in KERNELS.items():
        perf = float(attainable(i))
        bound = "memory" if i < ridge_point() else "compute"
        print(f"{name:16s} I={i:8.3f} FLOP/B  attainable {perf:7.1f} GFLOP/s ({bound}-bound)")
        ax.loglog(i, perf, "o", label=f"{name}: {perf:.0f} GFLOP/s")
    ax.axvline(ridge_point(), color="0.5", ls=":", label=f"ridge {ridge_point():.0f} FLOP/byte")
    ax.set(
        xlabel="arithmetic intensity (FLOP/byte)",
        ylabel="GFLOP/s",
        title="Roofline, example machine: 1 TFLOP/s, 100 GB/s",
    )
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "roofline.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
