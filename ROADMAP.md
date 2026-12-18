# Roadmap

v1 (now): 25 sims across eight domains, each with a plot and a known-answer test.

## Next

- More sims from the remaining learning modules, at the same bar: a Bode/Nyquist stability
  margin sim, an extended or unscented Kalman filter on a pendulum, MUSIC direction finding,
  SAR back-projection, a boost converter, field-oriented control transforms, battery state of
  charge with an EKF, a pipe-flow friction factor (Colebrook), a 2D truss, a speaker crossover.
- Video compression basics (DCT, quantisation, rate-distortion) from the video modules.
- A `make gallery` target that rebuilds the README table from the docstrings, so the two never
  drift apart.
- Optional interactive versions (sliders in a notebook) for the control and DSP sims.

## Not planned

- Design-grade models (losses, tolerances, standards compliance). This stays a teaching set.
- Heavy dependencies (control toolboxes, FEM packages): the point is that the maths is visible.
