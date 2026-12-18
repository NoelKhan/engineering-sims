"""LQR balance of an inverted pendulum on a cart.

A point mass m on a massless rod of length l rides on a cart of mass M, with the
angle theta measured from upright. Linearised about theta = 0 the state
x = [cart position, cart velocity, theta, theta rate] obeys x' = A x + B u.
The linear-quadratic regulator picks u = -K x to minimise the integral of
x' Q x + u' R u; K = R^-1 B' P, where P solves the continuous algebraic Riccati
equation A' P + P A - P B R^-1 B' P + Q = 0. The sim applies that gain to the
full nonlinear equations, starting 0.2 rad off vertical.

Source: control-systems-robotics-mastery/02-modern-control/02-lqr-control/inverted_pendulum_lqr.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are

M_CART, M_BOB, LENGTH, G = 1.0, 0.1, 0.5, 9.81


def linear_model():
    a = np.array(
        [
            [0, 1, 0, 0],
            [0, 0, -M_BOB * G / M_CART, 0],
            [0, 0, 0, 1],
            [0, 0, (M_CART + M_BOB) * G / (M_CART * LENGTH), 0],
        ]
    )
    b = np.array([[0], [1 / M_CART], [0], [-1 / (M_CART * LENGTH)]])
    return a, b


def lqr(q=np.diag([10.0, 1.0, 100.0, 1.0]), r=np.array([[0.1]])):
    a, b = linear_model()
    p = solve_continuous_are(a, b, q, r)
    k = np.linalg.solve(r, b.T @ p)
    return k, p


def nonlinear_rhs(_t, state, k):
    _x, xd, th, thd = state
    u = float(-(k @ state)[0])
    s, c = np.sin(th), np.cos(th)
    xdd = (u + M_BOB * LENGTH * thd**2 * s - M_BOB * G * s * c) / (M_CART + M_BOB * s**2)
    thdd = (G * s - xdd * c) / LENGTH
    return [xd, xdd, thd, thdd]


def simulate(theta0=0.2, t_end=6.0):
    k, _ = lqr()
    t = np.linspace(0, t_end, 601)
    sol = solve_ivp(nonlinear_rhs, (0, t_end), [0, 0, theta0, 0], t_eval=t, args=(k,), rtol=1e-8, atol=1e-10)
    u = -(k @ sol.y)[0]
    return sol.t, sol.y, u


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    k, _ = lqr()
    a, b = linear_model()
    print("K =", np.round(k, 3), " closed-loop eigenvalues:", np.round(np.linalg.eigvals(a - b @ k), 3))
    t, y, u = simulate()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    ax1.plot(t, y[0], label="cart position (m)")
    ax1.plot(t, y[2], label="angle (rad)")
    ax2.plot(t, u, color="C2", label="force (N)")
    ax1.set(title="LQR on the nonlinear cart-pole, 0.2 rad start")
    ax2.set(xlabel="time (s)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "lqr_pendulum.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
