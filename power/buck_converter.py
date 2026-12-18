"""Switched buck converter.

A buck converter chops the input with a switch at duty cycle D and smooths the
result with an LC filter, so in continuous conduction the average output is
Vout = D Vin. While the switch is on the inductor current rises by
(Vin - Vout) D / (L fs); that peak-to-peak ripple flows into the capacitor and
gives an output ripple of about dI / (8 fs C). The sim treats the converter as
two linear circuits (switch on, switch off with the diode conducting) and steps
through each with its exact matrix-exponential solution, so the waveforms show
the start-up ringing of the LC filter and the switching ripple without any
integration error. Switches and diode are ideal.

Source: electronics-power-engineering-mastery/02-intermediate-power-electronics/01-converters/buck_converter_sim.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

VIN, DUTY, L, C, R, FSW = 12.0, 0.5, 22e-6, 100e-6, 5.0, 100e3
STEPS_PER_PERIOD = 100


def _step_matrix(on, dt):
    """Exact one-step map for z = [iL, vC, 1] in one switch state."""
    a = np.array(
        [
            [0.0, -1 / L, VIN / L if on else 0.0],
            [1 / C, -1 / (R * C), 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    return expm(a * dt)


def simulate(periods=1000):
    dt = 1 / (FSW * STEPS_PER_PERIOD)
    n_on = int(round(DUTY * STEPS_PER_PERIOD))
    m_on, m_off = _step_matrix(True, dt), _step_matrix(False, dt)
    z = np.array([0.0, 0.0, 1.0])
    out = np.zeros((periods * STEPS_PER_PERIOD + 1, 2))
    k = 0
    for _ in range(periods):
        for j in range(STEPS_PER_PERIOD):
            z = (m_on if j < n_on else m_off) @ z
            if z[0] < 0:  # diode blocks: discontinuous conduction (not reached with these values)
                z[0] = 0.0
            k += 1
            out[k] = z[:2]
    t = np.arange(out.shape[0]) * dt
    return t, out[:, 0], out[:, 1]


def ripple_theory():
    vout = DUTY * VIN
    di = (VIN - vout) * DUTY / (L * FSW)
    return vout, di, di / (8 * FSW * C)


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    t, il, vc = simulate()
    last = slice(-10 * STEPS_PER_PERIOD, None)
    vout, di, dv = ripple_theory()
    print(f"Vout mean {vc[last].mean():.4f} V (D Vin = {vout:.2f} V)")
    print(
        f"iL ripple {np.ptp(il[last]):.4f} A (theory {di:.4f}), vC ripple {np.ptp(vc[last]) * 1e3:.2f} mV (theory {dv * 1e3:.2f})"
    )
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5))
    ax1.plot(t * 1e3, vc, lw=0.8, label="output voltage")
    ax1.plot(t * 1e3, il, lw=0.5, alpha=0.7, label="inductor current (A)")
    ax1.set(xlabel="time (ms)", title="Buck converter start-up: 12 V in, D = 0.5, 100 kHz")
    z = slice(-3 * STEPS_PER_PERIOD, None)
    ax2.plot((t[z] - t[z][0]) * 1e6, il[z], label="inductor current (A)")
    ax2b = ax2.twinx()
    ax2b.plot((t[z] - t[z][0]) * 1e6, vc[z], "C1", label="output voltage (V)")
    ax2.set(xlabel="time (us), steady state", ylabel="A")
    ax2b.set_ylabel("V")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.legend(loc="upper left", fontsize=8)
    ax2b.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "buck_converter.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
