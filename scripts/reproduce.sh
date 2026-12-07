#!/usr/bin/env bash
# Reproduce every headline number in chip/RESULTS.md from a clean checkout.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=./.venv/bin/python

echo "== 1/11  environment =="
./scripts/check-env.sh || true

echo
echo "== 2/11  model invariants + E4M3 bit-true self-test =="
$PY chip/model/test_model.py
$PY chip/bittrue/fp8.py

echo
echo "== 3/11  RTL bit-exact simulation (random INT8) =="
make -C chip/rtl sim

echo
echo "== 4/11  FP8 E4M3 multiplier, exhaustive (all 65,536 pairs) =="
make -C chip/rtl sim-fp8mul

echo
echo "== 5/11  RTL bit-exact simulation (requant) =="
make -C chip/rtl sim-requant

echo
echo "== 6/11  RTL co-simulation on real trained weights =="
make -C chip/rtl cosim

echo
echo "== 7/11  neural receiver BER (sparse pilots, 150 frames) =="
$PY chip/model/nr_neural_rx.py eval --snrs 0 5 10 15 20 --frames 150

echo
echo "== 8/11  channel-mismatch robustness (120 frames) =="
$PY chip/model/robustness.py --frames 120

echo
echo "== 9/11  modulation generality: 16/64/256-QAM (60 frames) =="
$PY chip/model/qam.py --snrs 5 10 15 20 --frames 60
$PY chip/model/qam.py --mod 64  --frames 60 --snrs 5 10 15 20
$PY chip/model/qam.py --mod 256 --frames 60 --snrs 20 25 30

echo
echo "== 10/11  FP8 quantisation penalty + compute budget =="
$PY chip/bittrue/eval_fp8.py --frames 40
$PY chip/model/budget.py

echo
echo "== 11/11  synthesis + golden vectors =="
./chip/synth/synth.sh
$PY chip/model/nr_neural_rx.py export --snr 15 --out chip/model/golden.npz

echo
echo "done."
