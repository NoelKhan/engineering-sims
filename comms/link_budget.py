"""Radio link budget with free-space path loss.

A link budget adds up gains and losses in decibels: received power
Pr = Pt + Gt + Gr - FSPL, with free-space path loss FSPL = 20 log10(4 pi d f / c)
(100.05 dB for 1 km at 2.4 GHz). The receiver noise floor is
-174 dBm/Hz + 10 log10(bandwidth) + noise figure, and the margin is the SNR
left after the SNR the modem needs. In free space every 6.02 dB of margin
doubles the range. The example is a 2.4 GHz point-to-point link; real links
also lose power to obstacles, rain and the ground, which this ignores.

Source: radio-telecomms-mastery/projects/02-link-budget-calculator/link_budget.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

C = 299_792_458.0
EXAMPLE = {
    "freq_hz": 2.4e9,
    "tx_power_dbm": 20.0,
    "tx_gain_dbi": 2.0,
    "rx_gain_dbi": 2.0,
    "bandwidth_hz": 20e6,
    "noise_figure_db": 6.0,
    "required_snr_db": 10.0,
}


def fspl_db(distance_m, freq_hz):
    return 20 * np.log10(4 * np.pi * np.asarray(distance_m) * freq_hz / C)


def noise_floor_dbm(bandwidth_hz, noise_figure_db):
    return -174.0 + 10 * np.log10(bandwidth_hz) + noise_figure_db


def budget(distance_m, p=EXAMPLE):
    pr = p["tx_power_dbm"] + p["tx_gain_dbi"] + p["rx_gain_dbi"] - fspl_db(distance_m, p["freq_hz"])
    snr = pr - noise_floor_dbm(p["bandwidth_hz"], p["noise_figure_db"])
    return {"rx_power_dbm": pr, "snr_db": snr, "margin_db": snr - p["required_snr_db"]}


def max_range_m(p=EXAMPLE):
    """Distance where the margin reaches 0 dB (closed form in free space)."""
    m1 = budget(1.0, p)["margin_db"]
    return float(10 ** (m1 / 20))


def main(out_dir=None):
    plt.switch_backend("Agg")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "plots"
    out.mkdir(parents=True, exist_ok=True)
    b = budget(1000.0)
    print(f"FSPL at 1 km: {fspl_db(1000.0, 2.4e9):.2f} dB")
    print(f"Pr={b['rx_power_dbm']:.2f} dBm, SNR={b['snr_db']:.2f} dB, margin={b['margin_db']:.2f} dB")
    print(f"max range (0 dB margin): {max_range_m() / 1000:.2f} km")
    d = np.logspace(1, 4.5, 300)
    sens = noise_floor_dbm(EXAMPLE["bandwidth_hz"], EXAMPLE["noise_figure_db"]) + EXAMPLE["required_snr_db"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogx(d, budget(d)["rx_power_dbm"], label="received power")
    ax.axhline(sens, color="r", ls="--", label=f"sensitivity {sens:.0f} dBm")
    ax.axvline(max_range_m(), color="k", ls=":", label=f"max range {max_range_m() / 1000:.1f} km")
    ax.set(xlabel="distance (m)", ylabel="power (dBm)", title="2.4 GHz link, 20 dBm, 2 dBi antennas, 20 MHz")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "link_budget.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
