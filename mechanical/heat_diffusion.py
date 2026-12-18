"""1D heat diffusion with an explicit finite-difference scheme.

The temperature in a rod obeys u_t = alpha u_xx. The FTCS scheme updates
u_i += r (u_i+1 - 2 u_i + u_i-1) with r = alpha dt / dx^2, and it is stable only
for r <= 1/2; above that the highest-frequency mode is multiplied by |1 - 4 r| > 1
each step and the solution blows up. With the ends held at 0 and a sine
starting profile, the exact solution is sin(pi x / L) exp(-alpha pi^2 t / L^2),
so the numerical error can be measured directly. The right panel shows the
same scheme at r = 0.6 starting from a hot spot.

Source: simulation-engineering-mastery/04-advanced-physics-pde/heat_diffusion.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ALPHA, LENGTH, NX = 0.01, 1.0, 51


def ftcs(u0, r, n_steps):
    u = np.array(u0, float)
    for _ in range(n_steps):
        u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
    return u


def grid():
    return np.linspace(0, LENGTH, NX)


def sine_mode_error(t_end=5.0, r=0.4):
    """Max error against the exact decaying sine mode at t_end."""
    x = grid()
    dx = x[1] - x[0]
    dt = r * dx**2 / ALPHA
    n = int(round(t_end / dt))
    u = ftcs(np.sin(np.pi * x / LENGTH), r, n)
    exact = np.sin(np.pi * x / LENGTH) * np.exp(-ALPHA * np.pi**2 * n * dt / LENGTH**2)
    return float(np.max(np.abs(u - exact))), u, exact


def hot_spot():
    u = np.zeros(NX)
    u[NX // 2] = 1.0
    return u


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    err, _, _ = sine_mode_error()
    print(f"r=0.4, t=5 s: max error vs exact {err:.2e}")
    x = grid()
    dx = x[1] - x[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.6))
    for t_end in (0.0, 2.0, 5.0, 10.0, 20.0):
        n = int(round(t_end / (0.4 * dx**2 / ALPHA)))
        ax1.plot(x, ftcs(np.sin(np.pi * x), 0.4, n), label=f"t = {t_end:g} s")
    ax1.set(xlabel="x (m)", ylabel="temperature", title="Stable, r = 0.4")
    for n in (0, 20, 40, 60):
        ax2.plot(x, ftcs(hot_spot(), 0.6, n), label=f"step {n}")
    print(f"r=0.6 after 60 steps: max |u| = {np.max(np.abs(ftcs(hot_spot(), 0.6, 60))):.1f}")
    ax2.set(xlabel="x (m)", title="Unstable, r = 0.6", ylim=(-3, 3))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "heat_diffusion.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
