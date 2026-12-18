"""Kalman filter tracking a constant-velocity target.

A target moves along a line with a velocity that wanders (white acceleration
noise of spectral density q), and a sensor reports its position every dt with
noise of standard deviation sigma. The state [position, velocity] evolves as
x_k+1 = F x_k + w, z_k = H x_k + v. Each step predicts (P = F P F' + Q) and
corrects with the gain K = P H' (H P H' + R)^-1. The covariance P does not
depend on the data, so it converges to the solution of the discrete algebraic
Riccati equation, and the filtered position is far less noisy than the raw
measurements.

Source: control-systems-robotics-mastery/02-modern-control/03-kalman-estimation/kalman_tracker.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def model(dt=0.1, q=0.5, sigma=1.0):
    f = np.array([[1.0, dt], [0.0, 1.0]])
    h = np.array([[1.0, 0.0]])
    qm = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    r = np.array([[sigma**2]])
    return f, h, qm, r


def run(n=500, seed=0, **kw):
    """Simulate truth and measurements, then filter. Returns a dict of arrays."""
    f, h, qm, r = model(**kw)
    rng = np.random.default_rng(seed)
    truth = np.zeros((n, 2))
    truth[0] = [0.0, 1.0]
    for i in range(1, n):
        truth[i] = f @ truth[i - 1] + rng.multivariate_normal([0, 0], qm)
    z = truth[:, 0] + rng.normal(0, np.sqrt(r[0, 0]), n)
    x = np.array([z[0], 0.0])
    p = np.diag([r[0, 0], 10.0])
    est = np.zeros((n, 2))
    est[0] = x
    p_pred = p
    for i in range(1, n):
        x = f @ x
        p_pred = f @ p @ f.T + qm
        gain = p_pred @ h.T / (h @ p_pred @ h.T + r)
        x = x + (gain * (z[i] - h @ x)).ravel()
        p = (np.eye(2) - gain @ h) @ p_pred
        est[i] = x
    return {"truth": truth, "z": z, "est": est, "p_pred": p_pred, "p": p}


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    res = run()
    meas_rmse = np.sqrt(np.mean((res["z"] - res["truth"][:, 0]) ** 2))
    kf_rmse = np.sqrt(np.mean((res["est"][50:, 0] - res["truth"][50:, 0]) ** 2))
    print(f"measurement RMSE={meas_rmse:.3f} m, filtered RMSE={kf_rmse:.3f} m")
    t = np.arange(len(res["z"])) * 0.1
    fig, ax = plt.subplots(figsize=(7, 4))
    sl = slice(0, 200)
    ax.plot(t[sl], res["z"][sl], ".", ms=3, color="0.6", label=f"measurements (RMSE {meas_rmse:.2f} m)")
    ax.plot(t[sl], res["truth"][sl, 0], "k", lw=1, label="truth")
    ax.plot(t[sl], res["est"][sl, 0], "C1", label=f"Kalman estimate (RMSE {kf_rmse:.2f} m)")
    ax.set(xlabel="time (s)", ylabel="position (m)", title="Constant-velocity Kalman filter")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "kalman_tracker.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
