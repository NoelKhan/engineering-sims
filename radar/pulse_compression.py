"""LFM pulse compression with a matched filter.

A long pulse carries energy, a short one resolves range. A linear-FM chirp of
duration T sweeps bandwidth B (s(t) = exp(j pi B/T t^2)), and correlating the
echo with the transmitted chirp (the matched filter) squeezes it into a sinc-like
peak about 1 / B wide: 0.886 / B at the -3 dB points, with the first sidelobes
near -13.3 dB. The compression ratio is about B T, here 100, so a 20 us pulse
resolves like a 0.2 us one (30 m of range). A Hamming weighting on the receive
filter is also shown: lower sidelobes for a wider mainlobe.

Source: radar-sonar-systems-mastery/01-radar-fundamentals/radar_processing_lab.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

B, T, FS = 5e6, 20e-6, 100e6


def chirp(b=B, t_pulse=T, fs=FS):
    t = np.arange(int(round(t_pulse * fs))) / fs - t_pulse / 2
    return np.exp(1j * np.pi * (b / t_pulse) * t**2)


def matched_filter_output(window=None):
    s = chirp()
    h = np.conj(s[::-1]) * (np.hamming(len(s)) if window == "hamming" else 1.0)
    y = np.abs(np.convolve(s, h))
    lag = (np.arange(len(y)) - (len(s) - 1)) / FS
    return lag, y / y.max()


def mainlobe_width(lag, y, level=1 / np.sqrt(2)):
    """Width between the two points where |y| falls to `level` (default -3 dB)."""
    k = int(np.argmax(y))
    r = k + int(np.nonzero(y[k:] < level)[0][0])
    left = k - int(np.nonzero(y[k::-1] < level)[0][0])
    x_r = np.interp(level, [y[r], y[r - 1]], [lag[r], lag[r - 1]])
    x_l = np.interp(level, [y[left], y[left + 1]], [lag[left], lag[left + 1]])
    return float(x_r - x_l)


def peak_sidelobe_db(y):
    k = int(np.argmax(y))
    d = np.diff(y[k:])
    first_null = k + int(np.nonzero(d > 0)[0][0])
    return float(20 * np.log10(y[first_null:].max()))


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for win in (None, "hamming"):
        lag, y = matched_filter_output(win)
        w, psl = mainlobe_width(lag, y), peak_sidelobe_db(y)
        name = win or "no weighting"
        print(f"{name}: -3 dB width {w * 1e9:.0f} ns (0.886/B = {0.886 / B * 1e9:.0f} ns), PSL {psl:.1f} dB")
        ax.plot(
            lag * 1e6, 20 * np.log10(np.maximum(y, 1e-6)), label=f"{name}: width {w * 1e9:.0f} ns, PSL {psl:.1f} dB"
        )
    ax.set(
        xlabel="delay (us)",
        ylabel="matched-filter output (dB)",
        title="LFM pulse compression, B = 5 MHz, T = 20 us",
        xlim=(-2, 2),
        ylim=(-60, 3),
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pulse_compression.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
