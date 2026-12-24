# engineering-sims

[![CI](https://github.com/NoelKhan/engineering-sims/actions/workflows/ci.yml/badge.svg)](https://github.com/NoelKhan/engineering-sims/actions/workflows/ci.yml)

25 small, runnable engineering simulations in Python: control, radar, signal processing,
communications, HPC, power, mechanical and acoustics. Each one is a single file that runs
headless in a second or two, saves one plot, and is checked by a test against a known answer:
a formula, a hand calculation or a textbook value.

They are **teaching simulations, not design tools**. The point is to see a classic result
happen in code you can read in one sitting and change.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python control/pid_step.py          # prints a summary, writes plots/pid_step.png
```

Run everything the way CI does (creates `.venv` if needed):

```bash
ci/run.sh --fast    # static checks + tests (every sim runs in a temp dir, RuntimeWarnings are errors)
ci/run.sh           # + regenerates plots/ and checks every PNG stays under 100 KB
```

Each script takes an optional output directory: `python radar/cfar.py /tmp/out`.

## Gallery

| Domain     | Sim                                               | What it shows                                                                         | Checked against                                                 | Plot                                                                             |
| ---------- | ------------------------------------------------- | ------------------------------------------------------------------------------------- | --------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| control    | [`pid_step`](control/pid_step.py)                 | PID on a mass-spring-damper: P leaves an offset of Kp/(k+Kp), the integral removes it | Final value within 1 %, settles in < 3 s, P-only offset = 20/22 | <img src="plots/pid_step.png" width="260" alt="pid_step plot">                   |
| control    | [`root_locus`](control/root_locus.py)             | Closed-loop poles of K/(s(s+2)(s+4)) as K grows                                       | Crossing at K = 48, s = ±j√8 (Routh); breakaway at −0.845       | <img src="plots/root_locus.png" width="260" alt="root_locus plot">               |
| control    | [`lead_compensator`](control/lead_compensator.py) | Frequency-response lead design for 4/(s(s+2)) to Kv = 20, PM ≥ 50°                    | Lead phase peak = asin((1−a)/(1+a)) at 1/(T√a); PM ≥ 50°        | <img src="plots/lead_compensator.png" width="260" alt="lead_compensator plot">   |
| control    | [`lqr_pendulum`](control/lqr_pendulum.py)         | LQR gain from the Riccati equation balancing the nonlinear cart-pole                  | CARE residual < 1e-8, stable eigenvalues, angle < 1 mrad at 6 s | <img src="plots/lqr_pendulum.png" width="260" alt="lqr_pendulum plot">           |
| control    | [`kalman_tracker`](control/kalman_tracker.py)     | Constant-velocity Kalman filter on noisy positions                                    | Covariance converges to the DARE solution; RMSE halves          | <img src="plots/kalman_tracker.png" width="260" alt="kalman_tracker plot">       |
| radar      | [`cfar`](radar/cfar.py)                           | Cell-averaging CFAR keeps the false-alarm rate fixed as noise changes                 | Monte Carlo Pfa within 15 % of 1e-3 (and 1e-2)                  | <img src="plots/cfar.png" width="260" alt="cfar plot">                           |
| radar      | [`pulse_compression`](radar/pulse_compression.py) | LFM chirp matched filter: 20 µs pulse, 0.2 µs resolution                              | −3 dB width 0.886/B, first sidelobe −13.3 dB                    | <img src="plots/pulse_compression.png" width="260" alt="pulse_compression plot"> |
| radar      | [`range_doppler`](radar/range_doppler.py)         | FMCW range-Doppler map with two targets                                               | Peaks within one range and one velocity bin of the truth        | <img src="plots/range_doppler.png" width="260" alt="range_doppler plot">         |
| dsp        | [`sampling_aliasing`](dsp/sampling_aliasing.py)   | A 7 kHz tone sampled at 10 kHz looks like 3 kHz                                       | Folding formula and FFT peak agree                              | <img src="plots/sampling_aliasing.png" width="260" alt="sampling_aliasing plot"> |
| dsp        | [`fir_window`](dsp/fir_window.py)                 | Window-method FIR low-pass: rectangular vs Hamming vs Blackman                        | Hamming ≥ 53 dB, Blackman ≥ 74 dB, symmetric taps               | <img src="plots/fir_window.png" width="260" alt="fir_window plot">               |
| dsp        | [`iir_butterworth`](dsp/iir_butterworth.py)       | Butterworth low-pass of order 2, 4, 8                                                 | −3.01 dB at cutoff, ≥ 20n dB/decade, monotonic passband         | <img src="plots/iir_butterworth.png" width="260" alt="iir_butterworth plot">     |
| dsp        | [`welch_psd`](dsp/welch_psd.py)                   | Welch PSD vs a single periodogram for a tone in white noise                           | Noise floor 2σ²/fs, Parseval area = variance                    | <img src="plots/welch_psd.png" width="260" alt="welch_psd plot">                 |
| comms      | [`qpsk_ber`](comms/qpsk_ber.py)                   | Monte Carlo QPSK bit error rate in AWGN                                               | Within 5 % of ½ erfc(√(Eb/N0))                                  | <img src="plots/qpsk_ber.png" width="260" alt="qpsk_ber plot">                   |
| comms      | [`rayleigh_fading`](comms/rayleigh_fading.py)     | BPSK in flat Rayleigh fading against AWGN                                             | Within 10 % of ½(1 − √(γ/(1+γ)))                                | <img src="plots/rayleigh_fading.png" width="260" alt="rayleigh_fading plot">     |
| comms      | [`link_budget`](comms/link_budget.py)             | 2.4 GHz free-space link budget and maximum range                                      | FSPL(1 km) = 100.05 dB; margin matches the hand calculation     | <img src="plots/link_budget.png" width="260" alt="link_budget plot">             |
| comms      | [`ofdm`](comms/ofdm.py)                           | OFDM over an 8-tap channel with and without a cyclic prefix                           | Exact recovery with the prefix, ISI without it                  | <img src="plots/ofdm.png" width="260" alt="ofdm plot">                           |
| hpc        | [`amdahl_gustafson`](hpc/amdahl_gustafson.py)     | Strong (Amdahl) vs weak (Gustafson) scaling                                           | Closed-form speedups, 20× limit at 95 % parallel                | <img src="plots/amdahl_gustafson.png" width="260" alt="amdahl_gustafson plot">   |
| hpc        | [`roofline`](hpc/roofline.py)                     | Roofline of an example 1 TFLOP/s, 100 GB/s machine with four kernels                  | Ridge at 10 FLOP/byte, triad bound = AI × bandwidth             | <img src="plots/roofline.png" width="260" alt="roofline plot">                   |
| power      | [`buck_converter`](power/buck_converter.py)       | Exact switched simulation of a 12 V → 6 V buck converter                              | Vout = D·Vin, ripple ΔI and ΔV match the formulas               | <img src="plots/buck_converter.png" width="260" alt="buck_converter plot">       |
| power      | [`droop_control`](power/droop_control.py)         | Two governors sharing a load step by frequency droop                                  | Steady Δf and the 2:1 sharing match the closed form             | <img src="plots/droop_control.png" width="260" alt="droop_control plot">         |
| power      | [`pv_mppt`](power/pv_mppt.py)                     | Perturb-and-observe MPPT on a single-diode PV model                                   | Tracks ≥ 99 % of the true maximum at 1000 and 600 W/m²          | <img src="plots/pv_mppt.png" width="260" alt="pv_mppt plot">                     |
| mechanical | [`sdof_vibration`](mechanical/sdof_vibration.py)  | Dynamic magnification and transmissibility of a damped oscillator                     | Peak at √(1−2ζ²), T(√2) = 1, time-domain amplitude within 1 %   | <img src="plots/sdof_vibration.png" width="260" alt="sdof_vibration plot">       |
| mechanical | [`heat_diffusion`](mechanical/heat_diffusion.py)  | FTCS heat equation: stable at r = 0.4, blows up at r = 0.6                            | Error < 1 % against the exact decaying sine mode                | <img src="plots/heat_diffusion.png" width="260" alt="heat_diffusion plot">       |
| mechanical | [`beam_fem`](mechanical/beam_fem.py)              | Euler-Bernoulli beam elements for a cantilever                                        | Tip deflection = PL³/3EI and qL⁴/8EI to 1e-9 with 1 element     | <img src="plots/beam_fem.png" width="260" alt="beam_fem plot">                   |
| acoustics  | [`rt60_sabine`](acoustics/rt60_sabine.py)         | Sabine and Eyring RT60, measured back with Schroeder integration                      | Sabine = 0.535 s by hand; T30 within 3 %                        | <img src="plots/rt60_sabine.png" width="260" alt="rt60_sabine plot">             |

## How the sims are built

- **One file each**, NumPy/SciPy/Matplotlib only, no shared helpers: copy one out and it still runs.
- **The docstring is the explanation**: what the sim shows and the key equation, in one paragraph.
- **Functions return numbers; `main()` plots.** Tests import the functions, so the plot and the
  test use the same code.
- **Headless and strict.** Matplotlib uses the Agg backend, nothing reads stdin, each run takes
  under 60 s (most take about a second) and passes with `python -W error::RuntimeWarning`, so a
  stray `nan`, overflow or divide-by-zero fails CI.
- **Seeded.** Monte Carlo sims use `numpy.random.default_rng(seed)`, so numbers and plots are
  reproducible with the pinned versions in `requirements.txt`.

## Where they come from

The maintainer keeps a private set of learning modules (`*-mastery` folders) with several
hundred generated example scripts. Most are textbook demos of uneven quality. This repo is the
curated cut: the clearest simulations, copied out, rewritten to be short and correct, and given
tests. The originals stay in place as study material. The source folder for each sim is named
at the bottom of its docstring.

Curating found real bugs in the originals. One example: the CA-CFAR demo computed its threshold
factor from the 16 cells on one side while averaging all 32, so its real false-alarm rate was
about 5e-4 instead of the 1e-3 it claimed. The test here would have caught it.

## Honest limits

- **Teaching simulations, not design tools.** Ideal switches, point masses, free space, flat
  fading, ideal sensors. Don't size a converter, a link or a beam from these numbers.
- Every model is the simplest one that shows its result; the docstring says what is left out.
- The roofline machine (1 TFLOP/s, 100 GB/s) is made up for illustration, not measured.
- Results are checked against closed forms and textbook values, not against hardware or
  commercial tools.
- Plots are tuned to stay small (under 100 KB) for the gallery, not for print.

## Layout

```
<domain>/<sim>.py         control, radar, dsp, comms, hpc, power, mechanical, acoustics
plots/<sim>.png           committed output of each sim (the gallery)
tests/test_known_answers.py   one or more known-answer checks per sim
tests/test_smoke.py       runs every sim as a script, headless, strict, under 60 s
ci/run.sh                 local CI; GitHub Actions runs `ci/run.sh --fast` on Python 3.10 and 3.12
```

## License

MIT, see [LICENSE](LICENSE). Contributions welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and
[ROADMAP.md](ROADMAP.md).
