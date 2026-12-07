#!/usr/bin/env python3
"""
Turn a measured MAC/RE into the hardware budget: throughput, TOPS, how many
8x8 tiles are needed for one slot, and the latency of a single tile.

    python3 budget.py                 # reads the trained checkpoint's size
    python3 budget.py --mac-per-re 24576
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nr_neural_rx as M

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prb", type=int, default=273)
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--slots-per-s", type=float, default=2000.0)   # 30 kHz SCS
    ap.add_argument("--slot-ms", type=float, default=0.5)
    ap.add_argument("--mac-per-re", type=float)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--tile", default="8x8")
    ap.add_argument("--clock-ghz", type=float, default=1.5)
    a = ap.parse_args()

    ck = os.path.join(os.path.dirname(os.path.abspath(__file__)), "neurorx.pt")
    if os.path.exists(ck):
        import torch
        meta = torch.load(ck, map_location="cpu", weights_only=False)
        a.width = meta.get("width", a.width)
        a.depth = meta.get("depth", a.depth)

    if a.mac_per_re is None:
        a.mac_per_re = M.macs_per_re(a.width, a.depth)
        print(f"model: width {a.width} depth {a.depth} cin 8 -> {a.mac_per_re:,.0f} MAC/RE")

    re_per_slot = a.prb * 12 * 14 * a.streams
    re_per_s = re_per_slot * a.slots_per_s
    mac_per_s = re_per_s * a.mac_per_re
    tmac_s = mac_per_s / 1e12
    tops = 2 * tmac_s

    rows, cols = (int(x) for x in a.tile.split("x"))
    tile_mac_cycle = rows * cols
    tile_mac_s = tile_mac_cycle * a.clock_ghz * 1e9
    tiles_needed = mac_per_s / tile_mac_s

    cycles_per_re = a.mac_per_re / tile_mac_cycle
    tile_re_per_s = (a.clock_ghz * 1e9) / cycles_per_re
    slot_latency_ms = re_per_slot / tile_re_per_s * 1e3

    print()
    print(f"design point        {a.prb} PRB, {a.streams} streams, {a.slots_per_s:.0f} slots/s")
    print(f"RE per slot         {re_per_slot:,}")
    print(f"RE per second       {re_per_s/1e6:,.0f} M")
    print(f"MAC per RE          {a.mac_per_re:,.0f}")
    print(f"compute             {tmac_s:,.1f} TMAC/s  =  {tops:,.0f} TOPS (FP8)")
    print()
    print(f"{a.tile} tile          {tile_mac_cycle} MAC/cycle @ {a.clock_ghz} GHz "
          f"= {tile_mac_s/1e9:,.0f} GMAC/s")
    print(f"tiles for real time {tiles_needed:,.0f}")
    print(f"one 8x8 tile/slot   {slot_latency_ms:,.1f} ms  (budget {a.slot_ms} ms)")
    print()
    print(f"one-tile bring-up:  {cycles_per_re:,.0f} cycles/RE, "
          f"{tile_re_per_s/1e3:,.1f} k RE/s")

if __name__ == "__main__":
    main()
