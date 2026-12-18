"""Frequency droop sharing between two generators.

When load rises on an AC grid, the extra energy first comes out of the spinning
masses and frequency falls. Each generator's governor answers with a droop
characteristic dP = -df / R, so no communication is needed and the units share
the extra load in inverse proportion to their droop R. With load damping D the
new steady state is df = -dP_load / (D + sum 1/R_i). The sim uses the per-unit
swing equation M df' = sum dP_m - dP_load - D df with a first-order governor
lag for each unit, for a 0.3 pu load step.

Source: electronics-power-engineering-mastery/04-expert-grid-systems/01-microgrid-control/droop_control.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

R1, R2 = 0.05, 0.10  # droop, pu frequency per pu power
M, D, TG = 10.0, 1.0, 0.5  # inertia 2H (s), load damping, governor time constant (s)
LOAD_STEP = 0.3


def rhs(_t, y):
    df, p1, p2 = y
    return [
        (p1 + p2 - LOAD_STEP - D * df) / M,
        (-df / R1 - p1) / TG,
        (-df / R2 - p2) / TG,
    ]


def simulate(t_end=30.0):
    t = np.linspace(0, t_end, 1501)
    sol = solve_ivp(rhs, (0, t_end), [0.0, 0.0, 0.0], t_eval=t, rtol=1e-9, atol=1e-12)
    return sol.t, sol.y


def steady_state():
    df = -LOAD_STEP / (D + 1 / R1 + 1 / R2)
    return df, -df / R1, -df / R2


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    t, (df, p1, p2) = simulate()
    dfs, p1s, p2s = steady_state()
    print(f"final df={df[-1]:.5f} pu (theory {dfs:.5f}); P1={p1[-1]:.4f} P2={p2[-1]:.4f} (theory {p1s:.4f}, {p2s:.4f})")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    ax1.plot(t, df * 50, label="frequency deviation on a 50 Hz base (Hz)")
    ax1.axhline(dfs * 50, color="k", ls=":", lw=0.8)
    ax2.plot(t, p1, label="unit 1, R = 0.05")
    ax2.plot(t, p2, label="unit 2, R = 0.10")
    ax2.set(xlabel="time (s)", ylabel="extra power (pu)")
    ax1.set(title="Droop response to a 0.3 pu load step")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "droop_control.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
