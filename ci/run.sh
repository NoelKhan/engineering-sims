#!/usr/bin/env bash
# shellcheck disable=SC2329  # stage_* functions are called indirectly
# engineering-sims local CI. Usage: ci/run.sh [--fast]   (STAGES=a,b to pick stages)
#   full : preflight, static, unit, sims (sims regenerates plots/ and fails if any PNG passes 100 KB)
#   fast : preflight, static, unit (unit already runs every sim headless, into a temp dir)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
FAST=0
for a in "$@"; do
  case "$a" in
    --fast) FAST=1 ;;
    -h|--help) sed -n 2,5p "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 64 ;;
  esac
done
if [ -n "${STAGES:-}" ]; then
  IFS=',' read -r -a RUN_STAGES <<<"$STAGES"
elif [ "$FAST" = 1 ]; then
  RUN_STAGES=(preflight static unit)
else
  RUN_STAGES=(preflight static unit sims)
fi

RUN_ID="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/.data/ci/$RUN_ID"
mkdir -p "$OUT"
PY="${ES_PYTHON:-$ROOT/.venv/bin/python}"
BASE_PY="${ES_BASE_PYTHON:-}"
if [ -z "$BASE_PY" ]; then
  if [ -x /usr/local/bin/python3.13 ]; then BASE_PY=/usr/local/bin/python3.13; else BASE_PY=python3; fi
fi
export PYTHONPYCACHEPREFIX="$ROOT/.data/pycache"
export PIP_CACHE_DIR="$ROOT/.data/pip-cache"
export MPLCONFIGDIR="$ROOT/.data/mpl"
export MPLBACKEND=Agg
DOMAINS=(control radar dsp comms hpc power mechanical acoustics)
RESULTS=()
FAILED=0

stage_preflight() {
  if [ ! -x "$PY" ]; then
    echo "creating .venv from $BASE_PY"
    "$BASE_PY" -m venv "$ROOT/.venv" || return 1
  fi
  "$PY" -c 'import sys; assert sys.version_info >= (3, 10), sys.version; print(sys.version)' || return 1
  if ! "$PY" -c 'import numpy, scipy, matplotlib, pytest, pyflakes' 2>/dev/null; then
    "$PY" -m pip install -q -r requirements-dev.txt || return 1
  fi
  "$PY" -c 'import numpy, scipy, matplotlib; print("numpy", numpy.__version__, "scipy", scipy.__version__, "matplotlib", matplotlib.__version__)'
}

stage_static() {
  "$PY" -m compileall -q "${DOMAINS[@]}" tests || return 1
  "$PY" -m pyflakes "${DOMAINS[@]}" tests || return 1
  if command -v shellcheck >/dev/null; then shellcheck ci/*.sh; else echo "shellcheck not installed; skipped"; fi
}

stage_unit() {
  "$PY" -m pytest -q -p no:cacheprovider -W error::RuntimeWarning
}

stage_sims() {
  local f
  for d in "${DOMAINS[@]}"; do
    for f in "$d"/*.py; do
      echo "--- $f"
      "$PY" -W error::RuntimeWarning "$f" </dev/null || return 1
    done
  done
  local big
  big=$(find plots -name '*.png' -size +100k)
  if [ -n "$big" ]; then echo "plots over 100 KB: $big"; return 1; fi
}

for s in "${RUN_STAGES[@]}"; do
  echo "=== stage: $s"
  start=$(date +%s)
  if "stage_$s" >"$OUT/$s.log" 2>&1; then status=PASS; else status=FAIL; FAILED=1; fi
  secs=$(( $(date +%s) - start ))
  tail -n 5 "$OUT/$s.log"
  echo "=== $s: $status (${secs}s)"
  RESULTS+=("| $s | $status | ${secs}s |")
done

{
  echo "# engineering-sims CI report ($RUN_ID)"
  echo
  echo "| stage | result | time |"
  echo "| --- | --- | --- |"
  printf '%s\n' "${RESULTS[@]}"
} >"$OUT/report.md"
cat "$OUT/report.md"
exit "$FAILED"
