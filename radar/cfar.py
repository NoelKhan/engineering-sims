"""Cell-averaging CFAR detection.

A radar range profile is mostly noise, and a fixed threshold would give a false
alarm rate that drifts with the noise level. Cell-averaging CFAR estimates the
local noise power from N reference cells around the cell under test (skipping a
few guard cells) and declares a detection when the cell exceeds alpha times
that average. For square-law detected Gaussian noise (exponential power),
P_fa = (1 + alpha / N)^-N, so alpha = N (P_fa^(-1/N) - 1) holds the false-alarm
rate fixed whatever the noise level. The sim checks that rate by Monte Carlo
and shows the adaptive threshold on a profile with three targets and a step in
the noise floor.

Source: radar-sonar-systems-mastery/01-radar-fundamentals/radar_processing_lab.py
(that version computes alpha from the cells on one side, 16, while averaging
both sides, 32, so its real false-alarm rate is about 5e-4 instead of 1e-3;
this copy uses the total count).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def cfar_alpha(pfa, n_ref_total):
    return n_ref_total * (pfa ** (-1.0 / n_ref_total) - 1.0)


def measured_pfa(pfa=1e-3, n_ref=16, trials=400_000, seed=1):
    """Fraction of noise-only cells that cross the CA-CFAR threshold."""
    rng = np.random.default_rng(seed)
    n = 2 * n_ref
    ref = rng.exponential(1.0, (trials, n))
    cut = rng.exponential(1.0, trials)
    return float(np.mean(cut > cfar_alpha(pfa, n) * ref.mean(axis=1)))


def ca_cfar(power, n_ref=16, n_guard=2, pfa=1e-3):
    """Threshold for every cell with a full window (NaN at the edges)."""
    alpha = cfar_alpha(pfa, 2 * n_ref)
    thr = np.full(power.shape, np.nan)
    w = n_ref + n_guard
    csum = np.concatenate([[0.0], np.cumsum(power)])
    for i in range(w, len(power) - w):
        left = csum[i - n_guard] - csum[i - w]
        right = csum[i + w + 1] - csum[i + n_guard + 1]
        thr[i] = alpha * (left + right) / (2 * n_ref)
    return thr


def demo_profile(seed=2):
    rng = np.random.default_rng(seed)
    noise_level = np.where(np.arange(1000) < 600, 1.0, 4.0)
    power = rng.exponential(1.0, 1000) * noise_level
    targets = {200: 30.0, 450: 60.0, 800: 120.0}  # cell -> mean power
    for cell, p in targets.items():
        power[cell] += p
    return power, targets


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    pfa = measured_pfa()
    print(f"design Pfa=1e-3, measured Pfa={pfa:.2e}")
    power, targets = demo_profile()
    thr = ca_cfar(power)
    hits = np.nonzero(power > np.nan_to_num(thr, nan=np.inf))[0]
    print("targets at", sorted(targets), "detections at", hits.tolist())
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(10 * np.log10(power), lw=0.7, label="received power")
    ax.plot(10 * np.log10(thr), "r", label="CA-CFAR threshold")
    ax.plot(hits, 10 * np.log10(power[hits]), "kv", label="detections")
    ax.set(
        xlabel="range cell",
        ylabel="power (dB)",
        title=f"CA-CFAR, 32 reference cells, design Pfa 1e-3 (measured {pfa:.1e})",
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "cfar.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
