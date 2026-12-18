"""Perturb-and-observe maximum power point tracking.

A solar panel's power P = V I(V) peaks at one voltage, and that voltage moves
with irradiance. The single-diode model (series and shunt resistance left out)
gives I = Isc G / 1000 - I0 (exp(V / (n Ns Vt)) - 1) for Ns cells. Perturb and
observe nudges the operating voltage by a fixed step and keeps going the same
way while power rises, reversing when it falls. It ends up oscillating within
a step or two of the maximum, and it follows the maximum when irradiance drops
from 1000 to 600 W/m^2 halfway through.

Source: renewable-energy-smart-grid-mastery/01-solar-pv/mppt_sim.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

ISC, VOC, NS, N_IDEAL, VT = 5.0, 21.0, 36, 1.3, 0.0257
I0 = ISC / np.expm1(VOC / (N_IDEAL * NS * VT))


def current(v, g=1000.0):
    return np.maximum(ISC * g / 1000.0 - I0 * np.expm1(np.asarray(v) / (N_IDEAL * NS * VT)), 0.0)


def power(v, g=1000.0):
    return np.asarray(v) * current(v, g)


def true_mpp(g=1000.0):
    res = minimize_scalar(lambda v: -power(v, g), bounds=(0, VOC), method="bounded", options={"xatol": 1e-6})
    return float(res.x), float(-res.fun)


def perturb_and_observe(n_steps=400, v0=12.0, dv=0.1):
    v, direction = v0, 1.0
    p_prev = float(power(v, 1000.0))
    log = []
    for k in range(n_steps):
        g = 1000.0 if k < n_steps // 2 else 600.0
        v += direction * dv
        p = float(power(v, g))
        if p < p_prev:
            direction = -direction
        p_prev = p
        log.append((g, v, p))
    return np.array(log)


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    log = perturb_and_observe()
    for g, part in [(1000.0, log[150:200]), (600.0, log[350:])]:
        vm, pm = true_mpp(g)
        print(
            f"G={g:.0f}: MPP {pm:.2f} W at {vm:.2f} V; P&O average {part[:, 2].mean():.2f} W ({part[:, 2].mean() / pm:.2%})"
        )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.6))
    v = np.linspace(0, VOC, 400)
    for g in (1000.0, 600.0):
        ax1.plot(v, power(v, g), label=f"{g:.0f} W/m^2")
        vm, pm = true_mpp(g)
        ax1.plot(vm, pm, "k*")
    ax1.set(xlabel="panel voltage (V)", ylabel="power (W)", title="P-V curves")
    ax2.plot(log[:, 2], label="tracked power")
    for k0, g in [(0, 1000.0), (200, 600.0)]:
        ax2.hlines(true_mpp(g)[1], k0, k0 + 200, colors="k", linestyles=":")
    ax2.set(xlabel="step", ylabel="power (W)", title="Perturb and observe (dV = 0.1 V)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pv_mppt.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
