"""BPSK over a Rayleigh fading channel.

In a flat Rayleigh fading channel the received amplitude |h| varies with
E|h|^2 = 1, so some symbols arrive in deep fades. Even with perfect channel
knowledge, the average bit error rate of coherent BPSK becomes
P_b = 0.5 (1 - sqrt(g / (1 + g))) with g the mean Eb/N0, which falls only as
1 / (4 g): about 10 times more power per decade of error rate, against the
waterfall of the AWGN curve 0.5 erfc(sqrt(g)). That gap is why real links use
diversity and coding. The sim draws a complex Gaussian h per bit and counts
errors.

Source: rf-wireless-communications-mastery/03-channel-models/01-awgn-fading/rayleigh_fading.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc


def theory_rayleigh(ebn0_db):
    g = 10 ** (np.asarray(ebn0_db) / 10)
    return 0.5 * (1 - np.sqrt(g / (1 + g)))


def theory_awgn(ebn0_db):
    return 0.5 * erfc(np.sqrt(10 ** (np.asarray(ebn0_db) / 10)))


def simulate_ber(ebn0_db, n_bits=1_000_000, seed=0):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, n_bits)
    x = 1.0 - 2.0 * bits
    h = (rng.standard_normal(n_bits) + 1j * rng.standard_normal(n_bits)) / np.sqrt(2)
    n0 = 1 / 10 ** (ebn0_db / 10)
    noise = np.sqrt(n0 / 2) * (rng.standard_normal(n_bits) + 1j * rng.standard_normal(n_bits))
    y = h * x + noise
    est = (np.conj(h) * y).real < 0  # coherent detection with perfect channel knowledge
    return float(np.mean(est != bits))


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    ebn0 = np.arange(0, 31, 5)
    sim = [simulate_ber(e) for e in ebn0]
    for e, s in zip(ebn0, sim):
        print(f"Eb/N0={e:2d} dB  Rayleigh simulated {s:.2e}  theory {theory_rayleigh(e):.2e}")
    fine = np.linspace(0, 30, 300)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(fine, theory_awgn(fine), label="AWGN (no fading)")
    ax.semilogy(fine, theory_rayleigh(fine), label="Rayleigh, theory")
    ax.semilogy(ebn0, sim, "o", label="Rayleigh, simulated")
    ax.set(
        xlabel="mean Eb/N0 (dB)", ylabel="bit error rate", title="BPSK: AWGN vs flat Rayleigh fading", ylim=(1e-6, 0.5)
    )
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "rayleigh_fading.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
