# Contributing to engineering-sims

Thanks for your interest! engineering-sims is a curated set of small engineering simulations,
each one a single readable file with a plot and a test against a known answer.

## Getting started

You need Python 3.10+.

```bash
ci/run.sh --fast    # creates .venv, static checks, all tests (every sim runs headless)
ci/run.sh           # + regenerates plots/ and checks their size
```

## Adding or changing a sim

A new sim should meet the same bar as the others:

1. One file in `<domain>/<sim>.py`, NumPy/SciPy/Matplotlib only, no imports from other sims.
2. A one-paragraph docstring: what it shows and the key equation. No marketing.
3. Functions that return numbers, and a `main(out_dir=None)` that prints a short summary and
   saves `<sim>.png` (Agg backend, `dpi=80`, under 100 KB).
4. Runs with no input in under 60 s and passes `python -W error::RuntimeWarning`.
5. At least one test in `tests/test_known_answers.py` against a known answer: a closed form, a
   hand calculation or a textbook value, with the tolerance justified. "It runs" is not enough.
6. Regenerate its plot with `ci/run.sh` and commit the PNG; add a gallery row to the README.

Prefer fixing or sharpening an existing sim over adding a near-duplicate. Wrong physics or a
test that passes for the wrong reason is the most valuable kind of bug report.

## Pull requests

- One change per pull request, with a short what and why.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/).

How changes land: this repository is published from the maintainer's main workspace. Accepted
pull requests are applied there with your authorship kept, then synced back here, so your PR may be
closed as "merged upstream" instead of merged with the button.
