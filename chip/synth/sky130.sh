#!/usr/bin/env bash
# Map the AERA-1 RTL to sky130 HD and measure real cell area.
#
# Unlike synth.sh (generic Yosys cells), this uses the actual sky130 standard
# cell library, so `stat -liberty` reports area in um^2 and tells us how much of
# it is sequential. Timing is still not measured: Yosys' `sta` pass rejects
# cell instances on this flow, and no OpenSTA/OpenROAD is installed here, so Fmax
# stays a projection. Area is a measurement.
#
# The liberty file is 12 MB and is not committed; it is fetched on first use and
# pinned by SHA-256.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR/../rtl"

LIB_DIR=../synth/lib
LIB=$LIB_DIR/sky130_fd_sc_hd__tt_025C_1v80.lib
LIB_URL=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
LIB_SHA=ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9

mkdir -p "$LIB_DIR"
if [ ! -f "$LIB" ]; then
    echo "fetching sky130 liberty (~12 MB) ..."
    curl -fsSL -o "$LIB" "$LIB_URL"
fi
echo "$LIB_SHA  $LIB" > "$LIB.sha256"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c "$LIB.sha256" >/dev/null
else
    shasum -a 256 -c "$LIB.sha256" >/dev/null
fi || { echo "ERROR: sky130 liberty sha256 mismatch (delete $LIB and retry)"; exit 1; }
rm -f "$LIB.sha256"

TOPS=${TOPS:-"attention_serial gemm_array"}
# attention_lanes maps to ~100k standard cells; add it explicitly:
#   TOPS="attention_lanes" ./chip/synth/sky130.sh
# Set FAST=1 for the reduced ABC script (fast_map.abc); area is then an upper
# bound, because scorr/dc2/dretime/fraig are skipped.
SRC="gemm_array.sv requant.sv attention_serial.sv attention_lanes.sv attention_lanes_ts.sv exp_lut.svh inv_lut.svh"

ABC_ARGS="-liberty ${LIB}"
if [ "${FAST:-0}" = "1" ]; then
    ABC_ARGS="${ABC_ARGS} -script ${SCRIPT_DIR}/fast_map.abc"
fi

for TOP in $TOPS; do
    LOG=../synth/yosys_sky130_${TOP}.log
    OUT=../synth/netlist_${TOP}_sky130.v
    # shellcheck disable=SC2086
    yosys -p "
      read_verilog -sv ${SRC}
      hierarchy -top ${TOP}
      synth -top ${TOP} -noabc
      dfflibmap -liberty ${LIB}
      abc ${ABC_ARGS}
      opt_clean
      stat -liberty ${LIB}
      write_verilog -noattr ${OUT}
    " > "$LOG" 2>&1 || { echo "=== ${TOP} FAILED (sky130) ==="; tail -30 "$LOG"; exit 1; }

    echo "=== ${TOP} (sky130 HD) ==="
    grep -E "^ +[0-9]+ +[0-9.E+]+ +sky130_fd_sc_hd__" "$LOG" \
        | awk '{cells += $1; types += 1} END {printf "  standard cells: %d (%d types)\n", cells, types}'
    grep -E "Chip area for module|of which used for sequential" "$LOG" | tail -2
    echo "netlist: $(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
    echo "log:     $(cd "$(dirname "$LOG")" && pwd)/$(basename "$LOG")"
    echo
done
