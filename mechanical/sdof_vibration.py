"""Forced vibration of a single-degree-of-freedom system.

A mass on a spring and damper, driven by a harmonic force F0 sin(w t), settles
to a vibration whose amplitude relative to the static deflection F0 / k is the
dynamic magnification 1 / sqrt((1 - r^2)^2 + (2 zeta r)^2), with r = w / wn.
It peaks at r = sqrt(1 - 2 zeta^2) with height 1 / (2 zeta sqrt(1 - zeta^2)).
The force passed to the base (transmissibility) is
sqrt(1 + (2 zeta r)^2) / sqrt((1 - r^2)^2 + (2 zeta r)^2): every curve crosses 1
at r = sqrt(2), so isolation only starts above that, and there more damping
makes isolation worse. A time-domain run checks one point of the formula.

Source: mechanical-engineering-mastery/12-dynamics-vibrations/vibration_analysis.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


def magnification(r, zeta):
    r = np.asarray(r, float)
    return 1.0 / np.sqrt((1 - r**2) ** 2 + (2 * zeta * r) ** 2)


def transmissibility(r, zeta):
    r = np.asarray(r, float)
    return np.sqrt(1 + (2 * zeta * r) ** 2) * magnification(r, zeta)


def time_domain_amplitude(r, zeta, wn=2 * np.pi, cycles=60):
    """Steady-state amplitude (x k / F0) from integrating m x'' + c x' + k x = F0 sin(w t)."""
    w = r * wn
    t_end = cycles * 2 * np.pi / w
    sol = solve_ivp(
        lambda t, y: [y[1], np.sin(w * t) - 2 * zeta * wn * y[1] - wn**2 * y[0]],
        (0, t_end),
        [0.0, 0.0],
        max_step=2 * np.pi / w / 50,
        rtol=1e-9,
        atol=1e-12,
    )
    tail = sol.t > t_end * 0.75
    return float(np.max(np.abs(sol.y[0][tail])) * wn**2)


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    r = np.linspace(0, 3, 600)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.6))
    for z in (0.05, 0.1, 0.25, 0.5):
        ax1.plot(r, magnification(r, z), label=f"zeta {z}")
        ax2.plot(r, transmissibility(r, z), label=f"zeta {z}")
    z = 0.1
    print(f"zeta={z}: peak at r={np.sqrt(1 - 2 * z**2):.4f}, height {1 / (2 * z * np.sqrt(1 - z**2)):.3f}")
    print(f"time-domain amplitude at r=0.8: {time_domain_amplitude(0.8, z):.4f} (formula {magnification(0.8, z):.4f})")
    ax2.axvline(np.sqrt(2), color="k", ls=":", lw=0.8)
    ax2.axhline(1, color="k", ls=":", lw=0.8)
    ax1.set(xlabel="frequency ratio r", ylabel="x k / F0", title="Dynamic magnification", ylim=(0, 10))
    ax2.set(xlabel="frequency ratio r", ylabel="F_T / F0", title="Transmissibility", ylim=(0, 6))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sdof_vibration.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
