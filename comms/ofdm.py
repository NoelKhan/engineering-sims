"""OFDM with a cyclic prefix over a multipath channel.

OFDM sends N QPSK symbols at once on N orthogonal subcarriers using an inverse
FFT. A multipath channel smears each block into the next, but if each block is
preceded by a cyclic prefix (a copy of its last samples) at least as long as
the channel's delay spread, the channel's linear convolution becomes a circular
one. The FFT then turns it into a single complex gain per subcarrier,
Y[k] = H[k] X[k], and a one-tap equaliser (divide by H[k]) undoes it. Without
the prefix, inter-symbol interference smears the constellation.

Source: radio-telecomms-mastery/03-modulation-coding/04-ofdm/ofdm_principle.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

N_SC, CP = 64, 16
CHANNEL = np.array([0.8, 0.0, 0.5, 0.0, 0.0, 0.35j, 0.0, -0.25])  # 8 taps, shorter than the prefix


def run(n_blocks=200, cp=CP, snr_db=None, seed=0):
    """Return (sent symbols, equalised symbols) for n_blocks OFDM blocks."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, (n_blocks, N_SC, 2))
    x = ((1 - 2 * bits[..., 0]) + 1j * (1 - 2 * bits[..., 1])) / np.sqrt(2)
    time = np.fft.ifft(x, axis=1) * np.sqrt(N_SC)
    tx = np.concatenate([time[:, N_SC - cp :], time], axis=1).ravel()
    rx = np.convolve(tx, CHANNEL)[: tx.size]
    if snr_db is not None:
        sigma = np.sqrt(np.mean(np.abs(rx) ** 2) / 10 ** (snr_db / 10) / 2)
        rx = rx + sigma * (rng.standard_normal(rx.size) + 1j * rng.standard_normal(rx.size))
    blocks = rx.reshape(n_blocks, N_SC + cp)[:, cp:]
    h = np.fft.fft(CHANNEL, N_SC)
    return x, np.fft.fft(blocks, axis=1) / np.sqrt(N_SC) / h


def symbol_error_rate(x, y):
    dec = (np.sign(y.real) + 1j * np.sign(y.imag)) / np.sqrt(2)
    return float(np.mean(~np.isclose(dec, x)))


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.6), sharex=True, sharey=True)
    for ax, cp, name in [(axs[0], CP, f"cyclic prefix {CP}"), (axs[1], 0, "no prefix")]:
        x, y = run(cp=cp, snr_db=25)
        ser = symbol_error_rate(x, y)
        print(f"{name}: symbol error rate at 25 dB SNR = {ser:.4f}")
        ax.plot(y.real.ravel(), y.imag.ravel(), ".", ms=1.5, alpha=0.5)
        ax.set(title=f"{name}, SER {ser:.3f}", xlabel="I", xlim=(-2, 2), ylim=(-2, 2), aspect="equal")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("Q")
    fig.suptitle("64-subcarrier OFDM, QPSK, 8-tap channel, one-tap equaliser")
    fig.tight_layout()
    fig.savefig(out / "ofdm.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
