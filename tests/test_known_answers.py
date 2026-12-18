"""Each sim checked against a known answer: a formula, a hand calculation or a textbook value."""

import numpy as np
import pytest

# control


def test_pid_removes_offset_and_settles(sim):
    m = sim("control/pid_step")
    t, x = m.simulate(20, 0, 0, t_end=100.0)  # lightly damped: let it ring out
    assert x[-1] == pytest.approx(20 / (2 + 20), abs=2e-3)  # P only: Kp / (k + Kp)
    t, x = m.simulate()
    assert x[-1] == pytest.approx(1.0, abs=0.01)
    assert m.settling_time(t, x, 1.0) < 3.0
    assert m.overshoot(x, 1.0) < 0.05


def test_root_locus_routh_crossing(sim):
    m = sim("control/root_locus")
    assert m.critical_gain() == pytest.approx(48.0, abs=1e-4)
    assert np.max(m.closed_loop_poles(48.0).imag) == pytest.approx(np.sqrt(8), abs=1e-4)
    assert m.breakaway_point() == pytest.approx(-2 + 2 / np.sqrt(3), abs=1e-6)


def test_lead_compensator_meets_spec(sim):
    m = sim("control/lead_compensator")
    for a in (0.1, 0.25, 0.5):
        s = 1j * m.W
        phase = np.degrees(np.angle((s * 1.0 + 1) / (a * s + 1)))
        assert phase.max() == pytest.approx(m.lead_max_phase(a), abs=0.05)
        assert m.W[np.argmax(phase)] == pytest.approx(1 / np.sqrt(a), rel=0.01)
    d = m.design()
    assert d["pm_uncomp"] == pytest.approx(18.0, abs=0.5)
    assert d["pm"] >= 50.0
    assert d["k"] * 2 == 20.0  # Kv = 20 (the lead network has unit DC gain)


def test_lqr_riccati_and_balance(sim):
    m = sim("control/lqr_pendulum")
    a, b = m.linear_model()
    q, r = np.diag([10.0, 1.0, 100.0, 1.0]), np.array([[0.1]])
    k, p = m.lqr(q, r)
    residual = a.T @ p + p @ a - p @ b @ np.linalg.solve(r, b.T @ p) + q
    assert np.abs(residual).max() < 1e-8
    assert np.all(np.linalg.eigvals(a - b @ k).real < 0)
    t, y, _ = m.simulate()
    assert abs(y[2, -1]) < 1e-3 and abs(y[0, -1]) < 0.02


def test_kalman_converges_to_dare(sim):
    from scipy.linalg import solve_discrete_are

    m = sim("control/kalman_tracker")
    f, h, qm, r = m.model()
    res = m.run()
    p_ss = solve_discrete_are(f.T, h.T, qm, r)
    assert np.allclose(res["p_pred"], p_ss, rtol=1e-6)
    rmse = np.sqrt(np.mean((res["est"][50:, 0] - res["truth"][50:, 0]) ** 2))
    assert rmse < 0.6  # measurement noise sigma is 1.0


# radar


def test_cfar_false_alarm_rate(sim):
    m = sim("radar/cfar")
    assert m.measured_pfa(pfa=1e-3) == pytest.approx(1e-3, rel=0.15)
    assert m.measured_pfa(pfa=1e-2, trials=100_000) == pytest.approx(1e-2, rel=0.1)
    power, targets = m.demo_profile()
    thr = m.ca_cfar(power)
    assert all(power[c] > thr[c] for c in targets)


def test_pulse_compression_width_and_sidelobes(sim):
    m = sim("radar/pulse_compression")
    lag, y = m.matched_filter_output()
    assert m.mainlobe_width(lag, y) == pytest.approx(0.886 / m.B, rel=0.05)
    assert m.peak_sidelobe_db(y) == pytest.approx(-13.3, abs=0.7)
    lag, yh = m.matched_filter_output("hamming")
    assert m.peak_sidelobe_db(yh) < -35


def test_range_doppler_finds_targets(sim):
    m = sim("radar/range_doppler")
    dr, dv = m.resolutions()
    assert dr == pytest.approx(1.0)
    found = sorted(m.find_peaks(m.range_doppler_map(m.beat_cube())))
    for (r, v), (rt, vt) in zip(found, sorted(m.TARGETS)):
        assert abs(r - rt) <= dr and abs(v - vt) <= dv


# dsp


def test_aliasing(sim):
    m = sim("dsp/sampling_aliasing")
    assert m.alias_frequency(7000, 10000) == 3000
    assert m.alias_frequency(12000, 10000) == 2000
    assert m.alias_frequency(4000, 10000) == 4000
    assert m.fft_peak_frequency(7000, 10000) == pytest.approx(3000, abs=10)


def test_fir_windows(sim):
    m = sim("dsp/fir_window")
    att = {w: m.stopband_attenuation(m.design(w)) for w in m.WINDOWS}
    assert att["hamming"] >= 53 and att["blackman"] >= 74
    assert att["boxcar"] < att["hamming"] < att["blackman"]
    taps = m.design("hamming")
    assert np.allclose(taps, taps[::-1])  # symmetric -> linear phase


def test_butterworth(sim):
    m = sim("dsp/iir_butterworth")
    for order in (2, 4, 8):
        g_fc, g_10 = m.gain_db(m.design(order), [m.FC, 10 * m.FC])
        assert g_fc == pytest.approx(-3.0103, abs=0.01)
        assert g_10 <= m.analog_gain_db(order, 10 * m.FC)  # bilinear: at least the analogue roll-off
    g = m.gain_db(m.design(4), np.linspace(1, m.FC, 200))
    assert np.all(np.diff(g) <= 1e-12)  # monotonic passband, no ripple


def test_welch_psd(sim):
    m = sim("dsp/welch_psd")
    x = m.make_signal()
    f, p = m.welch(x)
    assert np.median(p) == pytest.approx(2 * m.SIGMA**2 / m.FS, rel=0.05)
    assert f[np.argmax(p)] == pytest.approx(m.F_TONE, abs=1.0)
    assert np.sum(p) * (f[1] - f[0]) == pytest.approx(m.SIGMA**2 + m.AMP**2 / 2, rel=0.02)


# comms


@pytest.mark.parametrize("ebn0", [2, 4, 6])
def test_qpsk_ber(sim, ebn0):
    m = sim("comms/qpsk_ber")
    assert m.simulate_ber(ebn0) == pytest.approx(m.theory_ber(ebn0), rel=0.05)


@pytest.mark.parametrize("ebn0", [5, 15, 25])
def test_rayleigh_ber(sim, ebn0):
    m = sim("comms/rayleigh_fading")
    assert m.simulate_ber(ebn0) == pytest.approx(m.theory_rayleigh(ebn0), rel=0.1)


def test_link_budget_hand_calc(sim):
    m = sim("comms/link_budget")
    assert m.fspl_db(1000, 2.4e9) == pytest.approx(100.05, abs=0.01)
    assert m.noise_floor_dbm(20e6, 6) == pytest.approx(-94.99, abs=0.01)
    b = m.budget(1000.0)
    assert b["rx_power_dbm"] == pytest.approx(20 + 2 + 2 - 100.05, abs=0.01)
    assert b["margin_db"] == pytest.approx(-76.05 + 94.99 - 10, abs=0.02)
    assert m.budget(m.max_range_m())["margin_db"] == pytest.approx(0, abs=1e-9)
    assert m.fspl_db(2000, 2.4e9) - m.fspl_db(1000, 2.4e9) == pytest.approx(6.02, abs=0.01)


def test_ofdm_cyclic_prefix(sim):
    m = sim("comms/ofdm")
    x, y = m.run(cp=m.CP)
    assert np.abs(y - x).max() < 1e-9  # noiseless with prefix: exact recovery
    x, y = m.run(cp=0)
    assert np.abs(y - x).max() > 0.3  # without it, inter-symbol interference
    assert m.symbol_error_rate(*m.run(cp=0, snr_db=25)) > 0.01


# hpc


def test_amdahl_gustafson(sim):
    m = sim("hpc/amdahl_gustafson")
    assert m.amdahl(8, 0.95) == pytest.approx(1 / (0.05 + 0.95 / 8))
    assert m.amdahl(1, 0.9) == pytest.approx(1.0)
    assert m.amdahl(1e12, 0.95) == pytest.approx(20.0, rel=1e-6)
    assert m.amdahl(2, 0.5) == pytest.approx(4 / 3)
    assert m.gustafson(1024, 0.05) == pytest.approx(1024 - 0.05 * 1023)


def test_roofline(sim):
    m = sim("hpc/roofline")
    assert m.ridge_point() == 10.0
    assert m.attainable(2 / 24) == pytest.approx(100 * 2 / 24)
    assert m.attainable(m.KERNELS["DGEMM n=1024"]) == m.PEAK_GFLOPS
    assert m.attainable(m.ridge_point()) == pytest.approx(m.PEAK_GFLOPS)


# power


def test_buck_converter(sim):
    m = sim("power/buck_converter")
    t, il, vc = m.simulate()
    last = slice(-10 * m.STEPS_PER_PERIOD, None)
    vout, di, dv = m.ripple_theory()
    assert vc[last].mean() == pytest.approx(vout, rel=0.005)
    assert np.ptp(il[last]) == pytest.approx(di, rel=0.02)
    assert np.ptp(vc[last]) == pytest.approx(dv, rel=0.05)
    assert il.min() >= 0


def test_droop_sharing(sim):
    m = sim("power/droop_control")
    t, (df, p1, p2) = m.simulate()
    dfs, p1s, p2s = m.steady_state()
    assert df[-1] == pytest.approx(dfs, rel=1e-3)
    assert p1[-1] / p2[-1] == pytest.approx(m.R2 / m.R1, rel=1e-3)
    assert p1[-1] + p2[-1] - m.D * df[-1] == pytest.approx(m.LOAD_STEP, rel=1e-3)  # load relief covers the rest


def test_mppt_tracks_maximum(sim):
    m = sim("power/pv_mppt")
    assert float(m.current(m.VOC)) == pytest.approx(0, abs=1e-9)
    assert float(m.current(0)) == pytest.approx(m.ISC)
    log = m.perturb_and_observe()
    for g, part in [(1000.0, log[150:200]), (600.0, log[350:])]:
        assert part[:, 2].mean() >= 0.99 * m.true_mpp(g)[1]


# mechanical


def test_sdof_formulas(sim):
    m = sim("mechanical/sdof_vibration")
    for z in (0.05, 0.1, 0.25):
        r = np.linspace(0, 2, 200001)
        mag = m.magnification(r, z)
        assert r[np.argmax(mag)] == pytest.approx(np.sqrt(1 - 2 * z**2), abs=1e-4)
        assert mag.max() == pytest.approx(1 / (2 * z * np.sqrt(1 - z**2)), rel=1e-6)
        assert m.transmissibility(np.sqrt(2), z) == pytest.approx(1.0)
    assert m.time_domain_amplitude(0.8, 0.1) == pytest.approx(m.magnification(0.8, 0.1), rel=0.01)


def test_heat_diffusion(sim):
    m = sim("mechanical/heat_diffusion")
    err, u, exact = m.sine_mode_error()
    assert err < 0.01 * exact.max()
    assert np.abs(m.ftcs(m.hot_spot(), 0.5, 200)).max() <= 1.0  # stable at the limit
    assert np.abs(m.ftcs(m.hot_spot(), 0.6, 60)).max() > 1e3  # unstable above it


@pytest.mark.parametrize("n_el", [1, 3, 10])
def test_beam_fem_exact_at_tip(sim, n_el):
    m = sim("mechanical/beam_fem")
    _, w = m.solve_cantilever(n_el, tip_load=-1000.0)
    assert w[-1] == pytest.approx(m.exact_tip(tip_load=-1000.0), rel=1e-9)
    _, w = m.solve_cantilever(n_el, udl=-500.0)
    assert w[-1] == pytest.approx(m.exact_tip(udl=-500.0), rel=1e-9)
    assert m.exact_tip(tip_load=-1000.0) == pytest.approx(-0.0256, rel=1e-9)  # hand calc


# acoustics


def test_rt60(sim):
    m = sim("acoustics/rt60_sabine")
    assert m.sabine() == pytest.approx(0.161 * 240 / (80 * 0.1 + 80 * 0.6 + 108 * 0.15), rel=1e-12)
    assert m.sabine() == pytest.approx(0.535, abs=0.001)
    assert m.eyring() < m.sabine()  # Eyring is always shorter
    t, ir = m.synthetic_ir(m.sabine())
    assert m.t30(t, m.schroeder_db(ir)) == pytest.approx(m.sabine(), rel=0.03)
