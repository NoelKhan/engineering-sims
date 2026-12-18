"""Cantilever beam by finite elements.

An Euler-Bernoulli beam element has a deflection and a slope at each end and
cubic Hermite shape functions, giving the 4 x 4 stiffness matrix
EI / L^3 [[12, 6L, -12, 6L], [6L, 4L^2, -6L, 2L^2], ...]. Assembling the elements,
clamping the root (no deflection or slope) and solving K u = f gives the
deflected shape. For end loads and consistent distributed loads this element
reproduces the exact nodal deflections, so a cantilever with a tip load P
matches P L^3 / (3 EI) and one under uniform load q matches q L^4 / (8 EI)
with any number of elements. The example is a 2 m steel bar, 50 mm square.

Source: mechanical-engineering-mastery/10-fea-structural/simple_fem_solver.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

E = 200e9
SIDE = 0.05
I_AREA = SIDE**4 / 12
LENGTH = 2.0


def element_stiffness(le, ei=E * I_AREA):
    return (
        ei
        / le**3
        * np.array(
            [
                [12, 6 * le, -12, 6 * le],
                [6 * le, 4 * le**2, -6 * le, 2 * le**2],
                [-12, -6 * le, 12, -6 * le],
                [6 * le, 2 * le**2, -6 * le, 4 * le**2],
            ]
        )
    )


def solve_cantilever(n_el=10, tip_load=0.0, udl=0.0):
    """Return node positions and deflections (m) for a cantilever clamped at x = 0."""
    le = LENGTH / n_el
    ndof = 2 * (n_el + 1)
    k = np.zeros((ndof, ndof))
    f = np.zeros(ndof)
    fe = udl * np.array([le / 2, le**2 / 12, le / 2, -(le**2) / 12])
    for e in range(n_el):
        idx = slice(2 * e, 2 * e + 4)
        k[idx, idx] += element_stiffness(le)
        f[idx] += fe
    f[-2] += tip_load
    u = np.zeros(ndof)
    u[2:] = np.linalg.solve(k[2:, 2:], f[2:])
    return np.linspace(0, LENGTH, n_el + 1), u[0::2]


def exact_tip(tip_load=0.0, udl=0.0):
    ei = E * I_AREA
    return tip_load * LENGTH**3 / (3 * ei) + udl * LENGTH**4 / (8 * ei)


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    p, q = -1000.0, -500.0
    x, w_p = solve_cantilever(4, tip_load=p)
    _, w_q = solve_cantilever(4, udl=q)
    print(f"tip load: FEM {w_p[-1] * 1e3:.4f} mm, exact {exact_tip(tip_load=p) * 1e3:.4f} mm")
    print(f"uniform load: FEM {w_q[-1] * 1e3:.4f} mm, exact {exact_tip(udl=q) * 1e3:.4f} mm")
    xs = np.linspace(0, LENGTH, 200)
    ei = E * I_AREA
    exact_p = p * xs**2 * (3 * LENGTH - xs) / (6 * ei)
    exact_q = q * xs**2 * (6 * LENGTH**2 - 4 * LENGTH * xs + xs**2) / (24 * ei)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, exact_p * 1e3, "C0", label="exact, 1 kN tip load")
    ax.plot(x, w_p * 1e3, "C0o", label="4 elements")
    ax.plot(xs, exact_q * 1e3, "C1", label="exact, 0.5 kN/m uniform load")
    ax.plot(x, w_q * 1e3, "C1s", label="4 elements")
    ax.set(xlabel="x (m)", ylabel="deflection (mm)", title="Cantilever, 2 m steel bar 50 x 50 mm")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "beam_fem.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
