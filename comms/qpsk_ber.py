"""QPSK bit error rate in AWGN.

Gray-coded QPSK puts two bits on each symbol, one on the in-phase axis and one
on the quadrature axis, so it behaves like two independent BPSK channels and
has the same bit error rate as BPSK: P_b = Q(sqrt(2 Eb/N0)) = 0.5 erfc(sqrt(Eb/N0)),
at twice the bits per symbol. The sim sends random bits through additive white
Gaussian noise, makes hard decisions, and compares the counted error rate with
that formula.

Source: rf-wireless-communications-mastery/01-modulation-theory/02-digital-psk-qam/qpsk_sim.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc


def theory_ber(ebn0_db):
    return 0.5 * erfc(np.sqrt(10 ** (np.asarray(ebn0_db) / 10)))


def simulate_ber(ebn0_db, n_bits=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, n_bits)
    sym = ((1 - 2 * bits[0::2]) + 1j * (1 - 2 * bits[1::2])) / np.sqrt(2)  # Es = 1, Eb = 1/2
    n0 = 0.5 / 10 ** (ebn0_db / 10)
    rx = sym + np.sqrt(n0 / 2) * (rng.standard_normal(sym.size) + 1j * rng.standard_normal(sym.size))
    est = np.empty(n_bits, int)
    est[0::2] = rx.real < 0
    est[1::2] = rx.imag < 0
    return float(np.mean(est != bits))


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    ebn0 = np.arange(0, 11)
    sim = [simulate_ber(e) for e in ebn0]
    for e, s in zip(ebn0, sim):
        print(f"Eb/N0={e:2d} dB  simulated {s:.2e}  theory {theory_ber(e):.2e}")
    fine = np.linspace(0, 10, 200)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(fine, theory_ber(fine), label="0.5 erfc(sqrt(Eb/N0))")
    ax.semilogy(ebn0, np.maximum(sim, 1e-7), "o", label="simulated, 2 Mbit per point")
    ax.set(xlabel="Eb/N0 (dB)", ylabel="bit error rate", title="Gray-coded QPSK in AWGN", ylim=(1e-6, 0.2))
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "qpsk_ber.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
