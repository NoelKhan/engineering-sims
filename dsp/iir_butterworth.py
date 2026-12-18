"""Butterworth IIR low-pass filters.

A Butterworth filter of order n has the flattest possible passband:
|H(jw)|^2 = 1 / (1 + (w / wc)^(2n)). The gain is -3.01 dB at the cutoff for
every order and falls at 20 n dB per decade above it. The digital version uses
the bilinear transform, which pre-warps the cutoff so it lands exactly where
asked and squeezes the stopband towards Nyquist, so it attenuates a little
more than the analogue prototype. Second-order sections (sos) keep high orders
numerically stable.

Source: dsp-signal-processing-mastery/02-digital-filters/02-iir-filters/iir_filter_design.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

FS, FC = 48000.0, 1000.0


def design(order):
    return signal.butter(order, FC, fs=FS, output="sos")


def gain_db(sos, freqs):
    _, h = signal.sosfreqz(sos, worN=np.asarray(freqs, float), fs=FS)
    return 20 * np.log10(np.maximum(np.abs(h), 1e-15))


def analog_gain_db(order, f):
    return -10 * np.log10(1 + (np.asarray(f) / FC) ** (2 * order))


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    f = np.logspace(1, np.log10(FS / 2 * 0.999), 2000)
    fig, ax = plt.subplots(figsize=(7, 4))
    for order in (2, 4, 8):
        g = gain_db(design(order), f)
        g_fc, g_10 = gain_db(design(order), [FC, 10 * FC])
        print(
            f"order {order}: {g_fc:.2f} dB at fc, {g_10:.1f} dB at 10 fc (analogue {analog_gain_db(order, 10 * FC):.1f})"
        )
        ax.semilogx(f, g, label=f"order {order}")
    ax.axvline(FC, color="k", ls=":", lw=0.8)
    ax.axhline(-3.01, color="k", ls=":", lw=0.8)
    ax.set(
        xlabel="frequency (Hz)",
        ylabel="gain (dB)",
        title="Butterworth low-pass, fc = 1 kHz, fs = 48 kHz",
        ylim=(-160, 5),
    )
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "iir_butterworth.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
