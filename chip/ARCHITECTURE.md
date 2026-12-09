# AERA-1 — AI-native Edge RAN Accelerator

**A 6G PHY baseband tile: antenna compression → OFDM → inline neural receiver →
soft demapper.** This document is the design contract; every number here must be
reproduced by the model (`chip/model/`) and then by RTL (`chip/rtl/`).

Status: **v0.1 — architecture frozen for the Dec 2026 prototype.**
Author: Mayank Jain · workspace `~/nvidia-6g`.

---

## 1. Why this block, and not "a 6G SoC"

A full 6G baseband is RF + ADC/DAC + fronthaul + L1 + L2 + core. Three weeks of
work cannot touch all of it. The highest-leverage, most defensible slice is the
one where 2026 research says the gains are and where the latency is hardest:

> **The per-slot receive chain, with the neural network inline.**

Evidence:
- Inline PHY work must finish **inside the slot**; only in-process paths hold a
  100 µs control deadline under load (dApps study, arXiv:2609.07805).
- Neural receivers give 1–4× rate gains in the field, especially twin-trained
  (arXiv:2611.13490), and are now bandwidth-scalable with **linear** compute
  (SWAN-Rx, arXiv:2611.20058).
- **FP8 E4M3** preserves the gain within 0.05 dB while cutting bit-ops ~66×
  (arXiv:2609.31177) — so the arithmetic format is settled.

So AERA-1 is a **receiver tile**: everything from antenna samples to LLRs, with
the neural receiver as the star and the classical blocks around it.

**Out of scope for v1:** PA/ADC, RF, LDPC decoder silicon (LLRs leave the tile),
L2 scheduler silicon, core network.

---

## 2. Design point

| Parameter | Value | Rationale |
|---|---|---|
| Duplex / waveform | TDD, CP-OFDM | 6G baseline assumption |
| Channel bandwidth | **100 MHz** | FR1/FR3 sweet spot; keeps memory sane |
| Subcarrier spacing | 30 kHz | 0.5 ms slot, 35.7 µs symbol |
| FFT | 4096 | 3276 occupied subcarriers (273 PRB) |
| Sample rate | 122.88 Msps | 100 MHz × 1.2288 |
| gNB RX antennas | **64** | massive MIMO baseline |
| Spatial streams after compression | **8** | 4 UEs × 2 layers |
| Neural receiver | 2 layers, d=32, 4 heads, window W=8 | SWAN-Rx-style bounded attention |
| Precision | FP8 E4M3 weights/acts, FP16 accumulate | from arXiv:2609.31177 |
| Modulation | QPSK…256QAM | LLR count 4…16 per RE |
| Target latency | ≤ 1 OFDM symbol (35.7 µs) for the NN stage | inline requirement |
| Process (estimate) | 5 nm class | for area/power projection |

### Data-rate sanity check
- 273 PRB × 12 × 14 × 8 streams ≈ **366,912 RE/slot** across streams.
- 2000 slots/s → **734 M RE/s**.
- At 2 layers × 12 d² = 24,576 MAC/RE → **18.0 TMAC/s ≈ 36 TOPS (FP8)**.
- At ~2 TOPS/W (5 nm FP8, conservative) → **~18 W** for the NN stage. A cut-down
  d=16, 1-layer variant is **4.5 TOPS / ~2 W** and is the default for edge.

These are the numbers the model must confirm; if the model says 2× more, the
architecture changes, not the model.

**Measured (6 Dec 2026).** The CNN proxy in `chip/model/` costs **57,664 MAC/RE**
(width 32, depth 3, 8 input planes), i.e. **42.7 TMAC/s ≈ 85 TOPS (FP8)** at the
full 273-PRB / 8-stream point — 2.4× the attention estimate above. Convolution
with a 32×32 channel mix is simply more expensive than bounded attention with
`d=32, W=8`. The BER result transfers; the area budget must come from the
attention implementation, and the edge variant (1 stream, `d=16`) is the
practical bring-up target. `chip/model/budget.py` prints the full breakdown.

---

## 3. Block diagram

```
                   ┌──────────────────────── AERA-1 tile ────────────────────────┐
 64× IQ @122.88M   │                                                             │
 ────────────────► │  ┌──────────┐   ┌──────────────┐   ┌──────────────────────┐  │
                   │  │  CP rem  │──►│ 4096-pt FFT  │──►│ Antenna compression  │  │
                   │  │ + window │   │ mixed-radix  │   │ 64→8, complex GEMM   │  │
                   │  └──────────┘   └──────────────┘   └──────────┬───────────┘  │
                   │                                               │ 8 streams     │
                   │                                    ┌──────────▼───────────┐  │
                   │                                    │  RE grid SRAM        │  │
                   │                                    │  8 × 3276 × 14, FP16 │  │
                   │                                    └──────────┬───────────┘  │
                   │                                               │               │
                   │   ┌───────────────────────────────────────────▼───────────┐  │
                   │   │            NEURAL RECEIVER ENGINE (NRE)               │  │
                   │   │  ┌─────────┐  ┌──────────┐  ┌─────────┐  ┌─────────┐  │  │
                   │   │  │ patch   │─►│ windowed │─►│  FFN    │─►│  LLR    │  │  │
                   │   │  │ embed   │  │ attention│  │ GELU    │  │  head   │  │  │
                   │   │  │ (GEMM)  │  │ QK^T·soft│  │ (GEMM)  │  │ (GEMM)  │  │  │
                   │   │  └─────────┘  └──────────┘  └─────────┘  └─────────┘  │  │
                   │   │      ▲            ▲              ▲            │        │  │
                   │   │   FP8 MACs    softmax LUT    GELU LUT     FP16 acc     │  │
                   │   └────────────────────────────────────────────┼────────┘  │
                   │                                                │ LLRs      │
                   │   ┌────────────┐   ┌──────────┐   ┌────────────▼────────┐  │
                   │   │ RISC-V     │   │ DMA /    │   │  AXI-Stream out     │  │
                   │   │ control    │   │ descr.   │   │  (to LDPC / DU)     │  │
                   │   └────────────┘   └──────────┘   └─────────────────────┘  │
                   └─────────────────────────────────────────────────────────────┘
```

### 3.1 Front-end
- CP removal, per-symbol windowing.
- **4096-point FFT**, mixed-radix (radix-4/2), streaming, 1 sample/cycle at
  122.88 MHz → 4096 cycles/symbol ≈ 33 µs. Fits the 35.7 µs symbol budget with
  7% headroom. A 2 sample/cycle variant gives 2× margin.
- Output: 3276 complex REs × 64 antennas per symbol.

### 3.2 Antenna compression (the massive-MIMO enabler)
- 64 → 8 streams with a complex combiner `W` (64×8) per subcarrier.
- `W` can be classical (spatial DFT / SVD) or **learned** (a 64→8 linear layer);
  v1 supports both, chosen by control register.
- Cost: 3276 × 64×8 complex MAC/symbol ≈ 1.7 MMAC/symbol → **47 GMAC/s**, small.

### 3.3 Neural Receiver Engine (NRE)
Per stream, per RE:
1. **Patch embed**: concat (Re, Im, pilot flag, SNR) → 4 inputs → linear to d=32.
   GEMM: 4×32.
2. **Attention block ×2**:
   - RMSNorm → QKV projection (3d²), 4 heads × W=8.
   - `QKᵀ/√d` (W×d×W), causal-free softmax over the 8-RE window.
   - `AV` (W×d×W), output projection d².
   - Residual + RMSNorm + FFN (d→4d→d, GELU).
3. **LLR head**: linear d → 2·log₂(M) logits; LLR = difference of class logits
   (or max-log-MAP on learned constellation).

**Why bounded window W=8:** it makes compute **linear in bandwidth** (SWAN-Rx) and
gives a fixed-size attention tile — no full-grid attention, no quadratic blowup.

**Verified macro (this revision).** `chip/rtl/attention_head.sv` implements one
head (W=8, D=8) end-to-end in integers — `Q·Kᵀ`, 1/√8 scaling, max subtraction,
a 256-entry exp LUT, a 1793-entry reciprocal LUT (exact `floor(65536/Σe)`), the
weighted sum and a symmetric round to INT8. It is bit-exact against
`chip/bittrue/attention.py` on 20,016 windows / 1.28M outputs. Two synthesizable
forms exist. `chip/rtl/attention_serial.sv` reuses one MAC across queries, with
the same LUTs and rounding, bit-exact on the same set, ≤1,066 cycles (1,024 MACs)
per window; mapped to sky130 HD it is **0.121 mm²** (60 % sequential), measured.
It is the correctness vehicle. `chip/rtl/attention_lanes.sv` is the throughput
point: one lane per query, 64 MACs/cycle with the bank remapped between phases,
bit-exact on the same set and **22 cycles/window** (16 MAC cycles + 6 softmax
cycles). `RESULTS.md` §4 gives the resulting window rate and the wide-array
projection; Fmax is still projected.

**Sharing:** weights are shared across all 8 streams and all subcarriers. Only
activations scale.

### 3.4 Memory
| Buffer | Size | Notes |
|---|---|---|
| RE grid (8 streams × 3276 × 14, FP16 complex) | 1.47 MB | ping-pong per slot |
| NRE activations (8 × 3276 × d=32, FP8) | 838 KB | per symbol |
| Weights (2 layers + embed + head, FP8) | ~40 KB | shared, in SRAM/ROM |
| FFT twiddles | 32 KB | ROM |
| LUTs (exp, GELU, rsqrt, QAM) | 8 KB | ROM |
| **Total on-chip** | **~2.5 MB** | single 5 nm tile |

### 3.5 Interfaces
- **In**: 64× IQ, 122.88 Msps, 16-bit → 15.7 Gb/s. In the real system this comes
  from O-RAN 7.2x / eCPRI; for the prototype it is an AXI-Stream from a file.
- **Out**: LLRs, AXI-Stream, ~2–8 Gb/s depending on MCS.
- **Control**: AXI-Lite + RISC-V (Ibex-class) for descriptors, mode, and weights.
- **Weights**: AXI4 DMA from host DDR at boot, then on-chip.

---

## 4. Compute budget (must be reproduced by the model)

| Block | MAC/symbol | MAC/s (28k sym/s) | TOPS (×2) |
|---|---|---|---|
| FFT (butterflies) | ~246k | 6.9 G | 0.014 |
| Antenna compression | 1.68 M | 47 G | 0.094 |
| NRE (2×, d=32) | 644 M | 18.0 T | **36.0** |
| Demapper/LLR head | included | — | — |
| **Total** | ~646 M | **18.1 T** | **~36** |

GEMM array sizing: 32×32 FP8 MACs = 1024 MAC/cycle. At 2 GHz → 2.05 TMAC/s per
array. **9 arrays** ≈ 18.4 TMAC/s. At 36 TOPS that is ~9 mm² of 5 nm at ~2 TOPS/W.

Cut-down edge variant (d=16, 1 layer): 2.25 TMAC/s → **2 arrays**, ~4.5 TOPS,
~2 W. This is the recommended bring-up configuration.

---

## 5. Precision plan

| Tensor | Format | Rationale |
|---|---|---|
| Input IQ | int16 I/Q | ADC-limited |
| FFT output | FP16 | dynamic range |
| Antenna combiner | FP8 weights, FP16 acc | linear, tolerant |
| NRE weights | **FP8 E4M3** | within 0.05 dB of FP32 (arXiv:2609.31177) |
| NRE activations | FP8 E4M3 | same |
| Accumulate | FP16 | attention sums |
| Softmax | FP16 + 256-entry exp LUT | area |
| GELU / rsqrt | 256-entry LUT + linear interp | area |
| LLR out | int8 | LDPC convention |

**Quantization-aware training is mandatory.** The model exports both FP32 and
FP8/INT8 checkpoints; the bit-true simulator uses the same rounding as RTL.

Open question to test: **FP4 (E2M1) weights** halve storage again (paper shows
1.3–1.4 dB loss). v1 uses FP8; FP4 is a stretch goal behind a compile flag.

---

## 6. Verification strategy

Three independent implementations, each checked against the one above:

1. **PyTorch** (float) — reference BER vs SNR on TDL/CDL channels.
2. **Bit-true numpy/FP8** — must match PyTorch within 0.2 dB at 1% BLER.
3. **RTL (SystemVerilog)** — Verilator co-simulation on exported vectors; must be
   **bit-exact** vs the bit-true model, not "close".

Acceptance gates:
- G1: baseline LS+LMMSE reproduced (sanity: matches theory within 1 dB).
- G2: neural receiver ≥ baseline by ≥1 dB at 1% BER on at least one channel.
- G3: FP8 model within 0.2 dB of FP32.
- G4: RTL bit-exact on 10⁶ random vectors.
- G5: synthesis meets timing at target clock on the chosen flow.

Security gate (from arXiv:2610.30345): run a perturbation sweep and report BLER
degradation, because neural receivers are adversarially sensitive. **Done for
random pilot noise and pilot nulling** — the learned estimator degrades less than
LS+MMSE (`chip/model/perturb.py`, `RESULTS.md` §1). Worst-case adversarial
examples remain untested.

---

## 7. Build path (choose one per milestone)

| Stage | Tool | Output |
|---|---|---|
| Model | PyTorch 2.15 (MPS), numpy | BER curves, FLOPs, checkpoints |
| Bit-true | numpy + custom FP8 | golden vectors `.npz` |
| RTL | SystemVerilog + **Verilator** | cycle-accurate sim |
| Synthesis (ASIC) | **Yosys** + sky130 liberty (OpenLane in Docker) | area, timing, power estimate |
| Synthesis (FPGA) | Yosys + nextpnr (ECP5/Gowin) or vendor | bitstream, Fmax |
| Shuttle (optional) | TinyTapeout-class | GDS for a proof macro |

Local toolchain: `verilator`, `yosys` (with `stat -liberty` + `abc -liberty`),
`iverilog`. `chip/synth/sky130.sh` fetches the sky130 HD liberty, pins its SHA-256
and measures **area in µm²** locally: 0.500 mm² for the MAC array, 0.121 mm² for
the serialized attention tile and 0.686 mm² for the lane-parallel tile (fast ABC
map, upper bound). Timing and power still need OpenLane/OpenSTA, which need
Docker (absent on this Mac) — that runs in CI or on the GPU host later.

**Tiny tile (what actually fits a shuttle):** 1 stream, 64 subcarriers, d=16,
W=4, 16×16 INT8 systolic array, ~0.4 mm² in sky130. It proves the datapath, not
the 36 TOPS number.

---

## 8. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Model FLOPs exceed budget | architecture invalid | measure first; drop to d=16/1-layer; the tile is parameterised |
| Attention softmax latency | misses 35.7 µs | window W=8, streaming rows, LUT exp |
| sky130 too slow/dense for full tile | no full-chip GDS | shuttle only the Tiny tile; full design on FPGA |
| No FPGA board | cannot demonstrate real-time | Verilator + synthesis report is still a valid result; order a board early if wanted |
| Neural receiver overfits channel | fake gains | train on TDL/CDL mixture, test on held-out + twin channels (AODT) |
| Adversarial sensitivity | security claim | include perturbation test in G5 |

---

## 9. What "done" means on 31 Dec 2026

- [ ] `chip/model/` trains a neural receiver and reproduces G1–G3.
- [ ] `chip/bittrue/` is bit-exact and exports golden vectors.
- [ ] `chip/rtl/` simulates the GEMM+attention tile in Verilator, bit-exact.
- [ ] `chip/synth/` reports area/Fmax/power for sky130 and/or FPGA.
- [ ] `chip/RESULTS.md` has BER, TOPS, latency, area, power, and a comparison.
- [ ] A 5–8 page write-up suitable for arXiv/undergrad research venue.
