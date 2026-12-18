"""Room reverberation time: Sabine, Eyring and a Schroeder measurement.

Reverberation time RT60 is how long sound takes to decay by 60 dB after the
source stops. Sabine's formula RT60 = 0.161 V / A (V in m^3, A = sum of
surface area x absorption coefficient, in m^2 sabins) works for live rooms;
Eyring's RT60 = 0.161 V / (-S ln(1 - mean alpha)) is better when absorption is
high. To measure it, Schroeder's method integrates the squared impulse response
backwards from the end, which smooths the noisy decay into a clean curve, and a
line fitted between -5 and -35 dB (T30) is extended to 60 dB. Here a synthetic
impulse response (exponentially decaying noise) is built with the Sabine value
and measured back.

Source: acoustics-audio-mastery/03-room-acoustics/rt60_calc.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOM = (10.0, 8.0, 3.0)  # length, width, height (m)
ALPHA = {"floor": 0.10, "ceiling": 0.60, "walls": 0.15}
FS = 16000


def surfaces(room=ROOM):
    lx, ly, h = room
    return {"floor": lx * ly, "ceiling": lx * ly, "walls": 2 * (lx + ly) * h}


def sabine(room=ROOM, alpha=ALPHA):
    v = room[0] * room[1] * room[2]
    a = sum(s * alpha[k] for k, s in surfaces(room).items())
    return 0.161 * v / a


def eyring(room=ROOM, alpha=ALPHA):
    v = room[0] * room[1] * room[2]
    s = surfaces(room)
    total = sum(s.values())
    mean_alpha = sum(area * alpha[k] for k, area in s.items()) / total
    return 0.161 * v / (-total * np.log(1 - mean_alpha))


def synthetic_ir(rt60, seconds=1.5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    return t, rng.standard_normal(t.size) * 10 ** (-3 * t / rt60)  # amplitude falls 60 dB in rt60


def schroeder_db(ir):
    energy = np.cumsum(ir[::-1] ** 2)[::-1]
    return 10 * np.log10(np.maximum(energy / energy[0], 1e-30))


def t30(t, edc_db):
    fit = (edc_db <= -5) & (edc_db >= -35)
    slope, _ = np.polyfit(t[fit], edc_db[fit], 1)
    return -60.0 / slope


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    rt_s, rt_e = sabine(), eyring()
    t, ir = synthetic_ir(rt_s)
    edc = schroeder_db(ir)
    rt_m = t30(t, edc)
    print(f"Sabine {rt_s:.3f} s, Eyring {rt_e:.3f} s, Schroeder T30 of synthetic IR {rt_m:.3f} s")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, 20 * np.log10(np.abs(ir) + 1e-12), color="0.75", lw=0.3, label="impulse response (dB)")
    ax.plot(t, edc, "C0", label="Schroeder decay curve")
    ax.plot(t, -60 * t / rt_m, "r--", lw=1, label=f"T30 fit: RT60 = {rt_m:.3f} s")
    ax.set(
        xlabel="time (s)",
        ylabel="level (dB)",
        title=f"10 x 8 x 3 m room: Sabine {rt_s:.2f} s, Eyring {rt_e:.2f} s",
        ylim=(-90, 10),
        xlim=(0, 1.2),
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "rt60_sabine.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
