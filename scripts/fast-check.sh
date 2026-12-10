#!/usr/bin/env bash
# Fast checks: no BER sweeps, no synthesis. Intended for pre-commit and CI.
# The full evidence run is ./scripts/reproduce.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=./.venv/bin/python
test -x "$PY" || PY=python3

echo "== model invariants =="
$PY chip/model/test_model.py

echo
echo "== checkpoint provenance =="
$PY chip/model/checkpoint_manifest.py --check

echo
echo "== bit-true references =="
$PY chip/bittrue/fp8.py
$PY chip/bittrue/attention.py --selftest
$PY chip/model/coded.py --selftest
$PY chip/model/perturb.py --selftest

echo
echo "== RTL lint + bit-exact sims =="
make -C chip/rtl lint
make -C chip/rtl sim sim-fp8mul sim-requant sim-attention sim-attention-serial sim-attention-lanes sim-attention-lanes-ts

echo
echo "fast checks passed."
