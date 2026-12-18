"""PID step response of a mass-spring-damper.

A 1 kg mass on a spring (k = 2 N/m) and damper (c = 0.5 N s/m) is pushed by a
controller towards x = 1 m. The plant is m x'' + c x' + k x = u, and the
controller is u = Kp e + Ki integral(e) - Kd x' (derivative on the measurement,
so a setpoint step does not cause a derivative kick). With P alone the mass
stops short at x = Kp / (k + Kp) because the spring pushes back; the integral
term removes that steady-state error. The plot compares P, PI and PID.

Source: control-systems-robotics-mastery/01-classical-control/01-pid-tuning/pid_sim.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def simulate(kp=20.0, ki=5.0, kd=10.0, m=1.0, c=0.5, k=2.0, setpoint=1.0, t_end=20.0, dt=1e-3):
    """Return time and position arrays (semi-implicit Euler integration)."""
    n = int(round(t_end / dt))
    t = np.arange(n + 1) * dt
    x = np.zeros(n + 1)
    v = 0.0
    integral = 0.0
    for i in range(n):
        e = setpoint - x[i]
        integral += e * dt
        u = kp * e + ki * integral - kd * v
        a = (u - c * v - k * x[i]) / m
        v += a * dt
        x[i + 1] = x[i] + v * dt
    return t, x


def settling_time(t, x, target, band=0.02):
    """First time after which x stays within +/- band * target."""
    outside = np.nonzero(np.abs(x - target) > band * abs(target))[0]
    if outside.size == 0:
        return 0.0
    return float(t[min(outside[-1] + 1, len(t) - 1)])


def overshoot(x, target):
    return max(0.0, float(x.max() - target) / abs(target))


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, gains in [("P", (20, 0, 0)), ("PI", (20, 5, 0)), ("PID", (20, 5, 10))]:
        t, x = simulate(*gains)
        ts = settling_time(t, x, 1.0)
        ax.plot(t, x, label=f"{label}: final {x[-1]:.3f}, 2% settle {ts:.1f} s")
        print(f"{label:4s} final={x[-1]:.4f} overshoot={overshoot(x, 1.0):.1%} settle={ts:.2f}s")
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set(xlabel="time (s)", ylabel="position (m)", title="Step response of a mass-spring-damper")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pid_step.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
