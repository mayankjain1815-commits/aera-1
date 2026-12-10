#!/usr/bin/env bash
# Synthesise the AERA-1 RTL with Yosys and report generic cell/flop counts.
#
# Default targets: the INT8 MAC array, the serialized attention tile, the
# lane-parallel attention tile and its LUT-time-shared variant. The fully parallel attention_head.sv is a
# verification reference, not the microarchitecture; its ABC run is intractable
# on a laptop and it is skipped.
#
# This gives portable cell counts. For real sky130 area in um^2, run sky130.sh.
# See ../RESULTS.md §5 for both.
set -euo pipefail
cd "$(dirname "$0")/../rtl"

TOPS=${TOP:-${TOPS:-"gemm_array attention_serial attention_lanes attention_lanes_ts"}}
SRC="gemm_array.sv requant.sv attention_serial.sv attention_lanes.sv attention_lanes_ts.sv"

for TOP in $TOPS; do
    LOG=../synth/yosys_${TOP}.log
    OUT=../synth/netlist_${TOP}.v
    yosys -p "
      read_verilog -sv ${SRC}
      hierarchy -top ${TOP}
      synth -top ${TOP}
      stat
      write_verilog -noattr ${OUT}
    " > "$LOG" 2>&1 || { echo "=== ${TOP} FAILED ==="; tail -40 "$LOG"; exit 1; }

    echo "=== ${TOP} synthesis ==="
    grep -E '^ +[0-9]+ +cells$' "$LOG" | tail -1
    awk -v pat="=== ${TOP} ===" '$0==pat{n++} n==2' "$LOG" \
        | grep -E '\$_DFF|\$_SDFF|\$_ALDFF' \
        | awk '{s+=$1} END{print "  flops: " s}'
    echo "netlist: $(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
    echo "log:     $(cd "$(dirname "$LOG")" && pwd)/$(basename "$LOG")"
    echo
done
