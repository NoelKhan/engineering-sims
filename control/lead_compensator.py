"""Lead compensator design by frequency response.

The plant G(s) = 4 / (s (s + 2)) needs a velocity error constant Kv = 20 and a
phase margin of at least 50 degrees. Raising the gain to meet Kv alone leaves
only about 18 degrees of margin. A lead network Gc(s) = K (T s + 1) / (a T s + 1)
with a < 1 adds up to phi_max = asin((1 - a) / (1 + a)) of phase at
w = 1 / (T sqrt(a)). The textbook procedure picks a from the missing phase,
places phi_max at the new crossover (where the uncompensated gain is
-10 log10(1 / a) dB), and adds a few degrees of safety until the margin is met.

Source: control-systems-robotics-mastery/01-classical-control/04-lead-lag-compensator/lead_lag_design.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

W = np.logspace(-1, 3, 20000)


def plant(s):
    return 4.0 / (s * (s + 2.0))


def lead(s, k, t, a):
    return k * (t * s + 1.0) / (a * t * s + 1.0)


def margins(freq_resp, w=W):
    """Gain crossover frequency and phase margin (degrees)."""
    mag = np.abs(freq_resp)
    i = int(np.nonzero(mag < 1.0)[0][0])
    wc = float(np.interp(0.0, [np.log(mag[i]), np.log(mag[i - 1])], [w[i], w[i - 1]]))
    phase = np.degrees(np.unwrap(np.angle(freq_resp)))
    return wc, 180.0 + float(np.interp(wc, w, phase))


def lead_max_phase(a):
    return float(np.degrees(np.arcsin((1.0 - a) / (1.0 + a))))


def design(kv=20.0, pm_target=50.0):
    k = kv / 2.0  # Kv = lim s->0 s K G(s) = 2 K
    s = 1j * W
    _, pm0 = margins(k * plant(s))
    for safety in np.arange(5.0, 30.0, 0.5):
        phi = np.radians(pm_target - pm0 + safety)
        a = (1.0 - np.sin(phi)) / (1.0 + np.sin(phi))
        mag_db = 20 * np.log10(np.abs(k * plant(s)))
        wm = float(np.interp(-10 * np.log10(1 / a), mag_db[::-1], W[::-1]))
        t = 1.0 / (wm * np.sqrt(a))
        _, pm = margins(lead(s, k, t, a) * plant(s))
        if pm >= pm_target:
            return {"k": k, "t": t, "a": a, "pm_uncomp": pm0, "pm": pm, "wm": wm}
    raise RuntimeError("no lead design met the target")


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    d = design()
    print(
        f"uncompensated PM={d['pm_uncomp']:.1f} deg; lead a={d['a']:.3f} T={d['t']:.4f} "
        f"zero={1 / d['t']:.2f} pole={1 / (d['a'] * d['t']):.2f}; compensated PM={d['pm']:.1f} deg"
    )
    s = 1j * W
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    for label, resp in [
        ("K G(s)", d["k"] * plant(s)),
        ("Gc(s) G(s)", lead(s, d["k"], d["t"], d["a"]) * plant(s)),
    ]:
        ax1.semilogx(W, 20 * np.log10(np.abs(resp)), label=label)
        ax2.semilogx(W, np.degrees(np.unwrap(np.angle(resp))), label=label)
    ax1.axhline(0, color="k", lw=0.8)
    ax2.axhline(-180 + 50, color="r", ls="--", lw=0.8, label="-130 deg (50 deg margin)")
    ax1.set(ylabel="gain (dB)", title="Lead compensation of 4 / (s(s+2)), Kv = 20", ylim=(-60, 60))
    ax2.set(xlabel="frequency (rad/s)", ylabel="phase (deg)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "lead_compensator.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
