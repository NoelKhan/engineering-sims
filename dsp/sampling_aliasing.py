"""Sampling and aliasing.

Sampling at fs can only represent frequencies up to fs / 2 (the Nyquist
frequency). A tone above it folds back: a tone at f shows up at
|f - fs * round(f / fs)|. Here a 7 kHz tone sampled at 10 kHz gives exactly the
same samples as a 3 kHz tone, so no processing after the sampler can tell them
apart; that is why an analogue anti-alias filter comes first. The sim also
checks the folded frequency with an FFT of the samples.

Source: dsp-signal-processing-mastery/01-signals-systems/01-sampling-theorem/sampling_demo.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def alias_frequency(f, fs):
    return abs(f - fs * round(f / fs))


def fft_peak_frequency(f, fs, n=1000):
    x = np.cos(2 * np.pi * f * np.arange(n) / fs)
    spec = np.abs(np.fft.rfft(x * np.hanning(n)))
    return float(np.fft.rfftfreq(n, 1 / fs)[np.argmax(spec)])


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    f, fs = 7000.0, 10000.0
    fa = alias_frequency(f, fs)
    print(f"{f:.0f} Hz sampled at {fs:.0f} Hz appears at {fa:.0f} Hz (FFT peak {fft_peak_frequency(f, fs):.0f} Hz)")
    t = np.linspace(0, 1e-3, 2000)
    ts = np.arange(0, 1e-3, 1 / fs)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t * 1e3, np.cos(2 * np.pi * f * t), lw=0.8, label=f"{f / 1e3:.0f} kHz input")
    ax.plot(t * 1e3, np.cos(2 * np.pi * fa * t), "--", label=f"{fa / 1e3:.0f} kHz alias")
    ax.plot(ts * 1e3, np.cos(2 * np.pi * f * ts), "ko", label=f"samples at {fs / 1e3:.0f} kHz")
    ax.set(xlabel="time (ms)", ylabel="amplitude", title="A 7 kHz tone sampled at 10 kHz looks like 3 kHz")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "sampling_aliasing.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
