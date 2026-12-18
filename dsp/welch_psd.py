"""Power spectral density with Welch's method.

A single periodogram of noise is as noisy as the noise itself. Welch's method
splits the record into overlapping windowed segments and averages their
periodograms, trading frequency resolution for a steadier estimate. For white
noise of variance sigma^2 sampled at fs, the one-sided PSD is flat at
2 sigma^2 / fs, and by Parseval the area under the PSD equals the signal's
variance. The sim adds a 123 Hz tone of amplitude 0.5 (power 0.125) to unit
white noise and checks both.

Source: dsp-signal-processing-mastery/03-spectral-analysis/02-power-spectral-density/psd_demo.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

FS, F_TONE, AMP, SIGMA = 1000.0, 123.0, 0.5, 1.0


def make_signal(n=2**16, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    return AMP * np.sin(2 * np.pi * F_TONE * t) + rng.normal(0, SIGMA, n)


def welch(x, nperseg=1024):
    return signal.welch(x, fs=FS, nperseg=nperseg)


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    x = make_signal()
    f, p = welch(x)
    area = np.sum(p) * (f[1] - f[0])
    print(f"noise floor {np.median(p):.5f} /Hz (theory {2 * SIGMA**2 / FS:.5f}); peak at {f[np.argmax(p)]:.1f} Hz")
    print(f"area under PSD {area:.4f}, variance {np.var(x):.4f}, theory {SIGMA**2 + AMP**2 / 2:.4f}")
    f1, p1 = signal.periodogram(x[:4096], fs=FS)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(f1[1:], p1[1:], color="0.7", lw=0.5, label="single periodogram (4096 samples)")
    ax.semilogy(f, p, "C0", label="Welch, 1024-sample segments")
    ax.axhline(2 * SIGMA**2 / FS, color="r", ls="--", lw=0.8, label="2 sigma^2 / fs")
    ax.set(xlabel="frequency (Hz)", ylabel="PSD (1/Hz)", title="Tone in white noise: periodogram vs Welch")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "welch_psd.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
