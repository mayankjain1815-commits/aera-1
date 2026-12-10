# AERA-1 roadmap — 6 Dec → 31 Dec 2026

25 days. The goal is a **defensible chip-design result**, not a fabricated SoC.
Each milestone produces an artefact you can show, and each one is verifiable
against the layer below it.

---

## The end-of-year deliverable (definition of done)

By **31 Dec 2026** the workspace contains:

| # | Artefact | Proof it is real |
|---|---|---|
| 1 | `chip/model/` neural receiver | BER curves vs LS-MMSE on a Rayleigh channel; FLOP/param counts |
| 2 | `chip/bittrue/` FP8 model | bit-exact vs `torch`/numpy golden vectors, BER within 0.2 dB |
| 3 | `chip/rtl/` MAC/attention tile | Verilator sim, **bit-exact** vs the bit-true model |
| 4 | `chip/synth/` | Yosys area + Fmax on sky130 (or FPGA), power estimate |
| 5 | `chip/RESULTS.md` | one table: BER, TOPS, latency, area, power, vs baseline |
| 6 | `chip/PAPER.md` | 5–8 page write-up, arXiv-style |

**What is deliberately not promised:** a fabricated 6G SoC. A commercial 6G
baseband is 5–10 years and tens of millions of dollars. Three weeks buys the
*front half of a tapeout* — spec, model, RTL, synthesis — which is exactly what a
real chip team produces before committing silicon.

---

## Week 1 — 6–12 Dec: model and bit-true reference

- [x] Link-level model: OFDM, TDL/Rayleigh channel, LS+MMSE baseline.
- [x] Neural receiver (CNN proxy) + training loop.
- [x] Beat baseline: **+0.84 to +2.12 dB** equivalent gain, 15–20 dB (RESULTS §1).
- [x] Add 16-QAM so the LLR head is exercised (max-log ML demapper, +0.6–1.1 dB holds).
- [x] 64-QAM keeps a reduced gain; 256-QAM is an honest negative at 25–30 dB.
- [x] Coded BER (rate-1/2 K=7, soft Viterbi): gain survives FEC, +10→+30 %.
- [x] Checkpoint provenance manifest (`neurorx.manifest.json`, SHA-256).
- [x] `chip/bittrue/fp8.py`: E4M3 encode/decode + round-to-nearest, property tests.
- [x] FP8 quantisation penalty measured: **+1.8 % BER**, inside the 0.2 dB gate.
- [x] Export `golden.npz` (features, weights, expected LLRs) for RTL.

## Week 2 — 13–19 Dec: RTL compute tile

- [x] `chip/rtl/gemm_array.sv`: parameterised 8×8×32 MAC array (INT8 → INT32).
- [x] `chip/rtl/requant.sv`: shift + round + saturate (INT32 → INT8).
- [x] `chip/rtl/fp8_mul.sv`: E4M3 multiply (RNE, sticky, sat, NaN, signed zero) —
      **exhaustive 65,536/65,536 pairs, 0 mismatches** (`make -C chip/rtl sim-fp8mul`).
- [x] `chip/rtl/exp_lut.svh` + `inv_lut.svh`: 256-entry exp LUT and 1,793-entry
      exact reciprocal LUT, emitted by the bit-true Python reference.
- [x] `chip/rtl/attention_head.sv`: W=8, D=8 integer attention — bit-exact on
      20,016 windows / 1.28M outputs (`make -C chip/rtl sim-attention`).
- [x] `chip/rtl/attention_serial.sv`: serialized microarchitecture, bit-exact on
      the same set, ≤1,066 cycles/window, **15,068 cells / 2,020 flops**.
- [x] `chip/rtl/attention_lanes.sv`: lane-parallel microarchitecture, bit-exact on
      the same set, **22 cycles/window**, 64 shared multipliers
      (`make -C chip/rtl sim-attention-lanes`).
- [x] `chip/rtl/attention_lanes_ts.sv`: LUT-time-shared variant — bit-exact,
      40 cycles/window, 97,209 cells. Negative result: 8.9 % less area for 1.8×
      the cycles, so it loses on area × time.
- [x] Verilator testbenches: random INT8 (4.1M MACs), real trained weights
      (7.7M MACs), FP8 multiplier (65,536 exhaustive), requant (200k) — zero mismatches.

**Gate G4 — met.** Both datapaths are bit-exact: the INT8 accumulate path on
11.8M MACs (random + real trained weights) and the FP8 E4M3 precision path on
every possible input pair. The testbenches found two real bugs (requant
rounding overflow, 7/200k; FP8 dropped sticky bit, 660/65,536 one-ULP) and both
are fixed.

## Week 3 — 20–26 Dec: synthesis and budget closure

- [x] Sky130 area measured without Docker: `chip/synth/sky130.sh` maps with
      `abc -liberty` and reports `stat -liberty` area (0.621 mm² MAC + serialized
      tile; 0.686 mm² lane-parallel tile via `FAST=1`, an upper bound).
- [ ] Sky130 **timing** (OpenLane/OpenSTA container) — critical path, Fmax.
- [x] If no Docker: Yosys generic cells + `stat -liberty` sky130 area. nextpnr is
      not packaged for this Mac, so an FPGA Fmax is still open.
- [ ] Power estimate from switching activity (Yosys `power` or hand calc
      `α·C·V²·f` with the synthesized netlist).
- [ ] Close the loop: does the measured TOPS/area/power match `ARCHITECTURE.md`
      §2/§4? Update the doc to the *measured* numbers.

**Gate G5.** Timing met at target clock, or the clock is reduced and documented.

## Week 4 — 27–31 Dec: results and write-up

- [ ] `chip/RESULTS.md`: BER table, TOPS, latency, area, power, comparison to
      published neural-receiver accelerators.
- [ ] Reproduce every number from a clean checkout with one command:
      `scripts/reproduce.sh`.
- [ ] `chip/PAPER.md`: abstract, system model, architecture, results, threats to
      validity (adversarial sensitivity, channel mismatch).
- [ ] Optional: TinyTapeout-class shuttle submission of the tiny tile.

---

## Critical path and the one thing that can slip

The RTL + verification is the long pole. The model is already working; synthesis
is mostly waiting on tool runs. If anything has to give, cut **LDPC** (the
4-slot interleaved convolutional result already covers the interleaving question)
and the **pipelined attention datapath**, and ship the **bit-exact GEMM + softmax
tile** — the part that is unambiguously "a chip".

The lane-parallel attention tile is bit-exact at **22 cycles/window** (2.0× short
at 1 GHz, 48× faster than the serialized form); `RESULTS.md` §4 shows the
d=32/4-head workload needs 16,384 MACs/window and fits a 1,024-MAC array at
2.02 GHz on the same schedule. **Widening the bank is the next RTL step**, ahead
of any optional model work.

## Every day

```bash
cd ~/nvidia-6g
./scripts/check-env.sh          # repos, LFS, venv, tools
./.venv/bin/python chip/model/nr_neural_rx.py eval --snrs 0 5 10 15 20
make -C chip/rtl sim            # once RTL exists
```

## Dependencies still outside this Mac

- **NGC account** — needed for the Aerial containers, not for this chip work.
  Still blocked on the `1ds25ee073@dsce.edu.in` sign-in.
- **Cloud GPU** — needed to run cuPHY/AODT. The chip work runs on the M1 Pro.
- **OpenLane/OpenSTA** — needs Docker; run in CI or on the GPU host. The sky130
  liberty is fetched locally by `chip/synth/sky130.sh`, so area is measured here;
  only timing/power wait on OpenLane.
