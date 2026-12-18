"""Root locus of K / (s (s + 2) (s + 4)).

Closing a unity-feedback loop around G(s) = K / (s (s + 2) (s + 4)) gives the
characteristic equation s^3 + 6 s^2 + 8 s + K = 0. As K grows, the two poles
that start at 0 and -2 meet at the breakaway point (where d/ds of
s (s + 2) (s + 4) is zero, s = -0.845), leave the real axis, and cross into the
right half-plane. The Routh array puts that crossing at K = 6 * 8 = 48 and
s = +/- j sqrt(8). The sim traces the poles over K and finds both numerically.

Source: control-systems-robotics-mastery/01-classical-control/03-root-locus/root_locus_demo.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OPEN_LOOP_DEN = np.array([1.0, 6.0, 8.0, 0.0])  # s (s + 2) (s + 4)


def closed_loop_poles(gain):
    return np.roots(OPEN_LOOP_DEN + np.array([0.0, 0.0, 0.0, gain]))


def max_real_part(gain):
    return float(np.max(closed_loop_poles(gain).real))


def critical_gain(lo=1.0, hi=500.0, tol=1e-9):
    """Bisection for the gain at which the closed loop becomes unstable."""
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if max_real_part(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def breakaway_point():
    roots = np.roots(np.polyder(OPEN_LOOP_DEN))
    return float(roots[(roots.real > -2) & (roots.real < 0)].real[0])


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    gains = np.logspace(-2, 2.5, 600)
    poles = np.array([np.sort_complex(closed_loop_poles(k)) for k in gains])
    kc = critical_gain()
    wc = float(np.max(closed_loop_poles(kc).imag))
    print(f"critical gain K={kc:.3f} (Routh: 48), crossing at +/-j{wc:.3f} (sqrt 8 = {np.sqrt(8):.3f})")
    print(f"breakaway point s={breakaway_point():.4f}")
    fig, ax = plt.subplots(figsize=(6, 5))
    for j in range(3):
        ax.plot(poles[:, j].real, poles[:, j].imag, ".", ms=2)
    ax.plot([0, -2, -4], [0, 0, 0], "kx", ms=9, label="open-loop poles")
    ax.plot([0, 0], [wc, -wc], "ro", label=f"j-axis crossing, K = {kc:.1f}")
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="real", ylabel="imaginary", title="Root locus of K / (s(s+2)(s+4))", xlim=(-6, 2), ylim=(-6, 6))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "root_locus.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
