"""Window-method FIR low-pass design.

An ideal low-pass filter has a sinc impulse response that never ends; the
window method truncates it to N taps and multiplies by a window w[n]. The
window sets the trade-off: a rectangular window gives the narrowest transition
band but its first stopband sidelobe is only about 21 dB down (Gibbs ripple);
Hamming guarantees about 53 dB and Blackman about 74 dB, at the cost of a wider
transition. Measured from a stop edge at 0.3 x Nyquist, past the first
sidelobes, the 101-tap designs here reach about 35, 60 and 79 dB. Because
the taps are symmetric, every design has exactly linear phase (a constant
delay of (N - 1) / 2 samples).

Source: dsp-signal-processing-mastery/02-digital-filters/01-fir-filters/fir_filter_design.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

NUMTAPS, CUTOFF = 101, 0.2  # cutoff as a fraction of Nyquist
WINDOWS = ["boxcar", "hamming", "blackman"]


def design(window):
    return signal.firwin(NUMTAPS, CUTOFF, window=window)


def response_db(taps, n=8192):
    w, h = signal.freqz(taps, worN=n)
    return w / np.pi, 20 * np.log10(np.maximum(np.abs(h), 1e-12))


def stopband_attenuation(taps, stop_edge=0.3):
    f, db = response_db(taps)
    return float(-db[f >= stop_edge].max())


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for win in WINDOWS:
        taps = design(win)
        att = stopband_attenuation(taps)
        print(f"{win:9s} stopband attenuation {att:.1f} dB")
        f, db = response_db(taps)
        ax.plot(f, db, lw=1, label=f"{win}: {att:.0f} dB stopband")
    ax.axvline(CUTOFF, color="k", ls=":", lw=0.8)
    ax.set(
        xlabel="frequency (x Nyquist)",
        ylabel="gain (dB)",
        title="101-tap FIR low-pass, cutoff 0.2, by window",
        ylim=(-120, 5),
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fir_window.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
