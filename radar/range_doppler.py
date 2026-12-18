"""FMCW range-Doppler map.

An FMCW radar sends a train of chirps of slope k = B / Tc. A target at range R
returns each chirp delayed, which after mixing leaves a beat tone at
f_b = 2 k R / c; a moving target also shifts the beat phase from one chirp to
the next by 4 pi v Tc / lambda. A window and FFT over the samples of each chirp
(fast time) gives range; a second FFT across chirps (slow time) gives radial
velocity. Range resolution is c / (2 B) and velocity resolution is
lambda / (2 Nc Tc). The sim builds the beat-signal cube for two targets in
noise (ignoring range migration over the frame) and finds them on the map.

Source: radar-sonar-systems-mastery/01-radar-fundamentals/radar_processing_lab.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

C = 3e8
FC, BW, TC, NS, NC = 77e9, 150e6, 50e-6, 256, 128
LAM = C / FC
FS = NS / TC
TARGETS = [(40.0, 5.0), (100.0, -8.0)]  # (range m, radial velocity m/s, + = receding)


def resolutions():
    return C / (2 * BW), LAM / (2 * NC * TC)


def beat_cube(targets=TARGETS, snr_db=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n = np.arange(NS)[None, :]
    m = np.arange(NC)[:, None]
    slope = BW / TC
    x = np.zeros((NC, NS), complex)
    for r, v in targets:
        fb = 2 * slope * r / C
        x += np.exp(2j * np.pi * (fb * n / FS + 2 * v / LAM * m * TC))
    sigma = 10 ** (-snr_db / 20) / np.sqrt(2)
    return x + sigma * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))


def range_doppler_map(x):
    w = np.hanning(NC)[:, None] * np.hanning(NS)[None, :]
    rd = np.fft.fftshift(np.fft.fft2(x * w), axes=0)
    return 20 * np.log10(np.abs(rd) + 1e-12)


def axes():
    dr, dv = resolutions()
    return np.arange(NS) * dr, (np.arange(NC) - NC // 2) * dv


def find_peaks(rd_db, count=2, guard=3):
    rd = rd_db.copy()
    r_ax, v_ax = axes()
    found = []
    for _ in range(count):
        i, j = np.unravel_index(np.argmax(rd), rd.shape)
        found.append((float(r_ax[j]), float(v_ax[i])))
        rd[max(i - guard, 0) : i + guard + 1, max(j - guard, 0) : j + guard + 1] = -np.inf
    return found


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    rd = range_doppler_map(beat_cube())
    dr, dv = resolutions()
    print(f"range resolution {dr:.2f} m, velocity resolution {dv:.3f} m/s")
    print("targets", TARGETS, "found", [(round(r, 1), round(v, 2)) for r, v in find_peaks(rd)])
    r_ax, v_ax = axes()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    keep = r_ax <= 150  # crop to the targets: the full noisy map makes a large PNG
    im = ax.imshow(
        (rd - rd.max())[:, keep],
        aspect="auto",
        origin="lower",
        extent=[r_ax[0], r_ax[keep][-1], v_ax[0], v_ax[-1]],
        vmin=-40,
        vmax=0,
        cmap="viridis",
        interpolation="nearest",
    )
    fig.colorbar(im, ax=ax, label="dB")
    ax.set(xlabel="range (m)", ylabel="radial velocity (m/s)", title="FMCW range-Doppler map, 77 GHz, two targets")
    fig.tight_layout()
    fig.savefig(out / "range_doppler.png", dpi=60)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
