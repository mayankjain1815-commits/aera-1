#!/usr/bin/env bash
# Reproduce every headline number in chip/RESULTS.md from a clean checkout.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=./.venv/bin/python

echo "== 1/14  environment =="
./scripts/check-env.sh || true

echo
echo "== 2/14  model invariants + checkpoint provenance + E4M3 self-test =="
$PY chip/model/test_model.py
$PY chip/model/checkpoint_manifest.py --check
$PY chip/bittrue/fp8.py

echo
echo "== 3/14  RTL bit-exact simulation (random INT8) =="
make -C chip/rtl sim

echo
echo "== 4/14  FP8 E4M3 multiplier, exhaustive (all 65,536 pairs) =="
make -C chip/rtl sim-fp8mul

echo
echo "== 5/14  RTL bit-exact simulation (requant) =="
make -C chip/rtl sim-requant

echo
echo "== 6/14  windowed-attention head, fully parallel, bit-exact =="
make -C chip/rtl sim-attention

echo
echo "== 7/14  windowed-attention tile, serialized, bit-exact =="
make -C chip/rtl sim-attention-serial

echo
echo "== 8/14  RTL co-simulation on real trained weights =="
make -C chip/rtl cosim

echo
echo "== 9/14  neural receiver BER (sparse pilots, 150 frames) =="
$PY chip/model/nr_neural_rx.py eval --snrs 0 5 10 15 20 --frames 150

echo
echo "== 10/14  channel-mismatch robustness (120 frames) =="
$PY chip/model/robustness.py --frames 120

echo
echo "== 11/14  modulation generality: 16/64/256-QAM (60 frames) =="
$PY chip/model/qam.py --snrs 5 10 15 20 --frames 60
$PY chip/model/qam.py --mod 64  --frames 60 --snrs 5 10 15 20
$PY chip/model/qam.py --mod 256 --frames 60 --snrs 20 25 30

echo
echo "== 12/14  coded BER after FEC (100/150 slots per point) =="
$PY chip/model/coded.py --frames 100 --snrs 0 2 4 6
$PY chip/model/coded.py --frames 150 --snrs 8 10 12

echo
echo "== 13/14  FP8 quantisation penalty + compute budget =="
$PY chip/bittrue/eval_fp8.py --frames 40
$PY chip/model/budget.py

echo
echo "== 14/14  synthesis + golden vectors =="
./chip/synth/synth.sh
$PY chip/model/nr_neural_rx.py export --snr 15 --out chip/model/golden.npz

echo
echo "done."
