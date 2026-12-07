#!/usr/bin/env bash
# Synthesise the AERA-1 MAC array with Yosys and report cell counts.
# No sky130 liberty is installed on this Mac, so area/power stay first-order;
# the cell count is exact. See ../../chip/RESULTS.md for the interpretation.
set -euo pipefail
cd "$(dirname "$0")/../rtl"

TOP=${TOP:-gemm_array}
LOG=../synth/yosys_${TOP}.log
OUT=../synth/netlist_${TOP}.v

yosys -p "
  read_verilog -sv gemm_array.sv requant.sv
  hierarchy -top ${TOP}
  synth -top ${TOP}
  stat
  write_verilog -noattr ${OUT}
" > "$LOG" 2>&1 || { tail -40 "$LOG"; exit 1; }

echo "=== ${TOP} synthesis ==="
awk '/^=== '"${TOP}"' ===$/{n++} n==2' "$LOG" | sed '/^6\. Executing/,$d'
echo
echo "netlist: $(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
echo "log:     $(cd "$(dirname "$LOG")" && pwd)/$(basename "$LOG")"
