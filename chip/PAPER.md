# AERA-1: An AI-Native 6G PHY Receive Tile with an Inline Learned Channel Estimator

**Mayank Jain**
NVIDIA 6G Developer Program — `1ds25ee073@dsce.edu.in`
6 December 2026

*(Draft. Every number in §7 is produced by `scripts/reproduce.sh`; see
`chip/RESULTS.md` for the raw runs.)*

---

## Abstract

Sixth-generation cellular systems move the physical layer from "estimate the
channel, then demodulate" to "learn the receiver end-to-end". The barrier is no
longer accuracy — neural receivers have matched or beaten classical ones for
several years — but **latency**: a receiver must produce soft bits for every
resource element of every 0.5 ms slot, on inline hardware, at a power budget set
by the radio unit. This paper specifies **AERA-1**, a receive-side PHY tile that
runs a learned channel estimator *inline* between OFDM demodulation and a
closed-form MMSE demapper, and reports a measured, bit-exact path from a floating
point model to synthesised RTL.

Contributions, all reproducible on a laptop:

1. **A receiver design that cannot be worse than the baseline.** The network
   predicts a correction to the LS channel estimate and keeps the exact MMSE
   demapper; its output head is zero-initialised. At step 0 it is bit-identical
   to LS+MMSE.
2. **A measured gain of +0.7 to +1.9 dB** over LS+MMSE on a frequency-selective
   Rayleigh channel with sparse pilots, reaching **21 % lower BER** at 20 dB,
   and shown not to reverse under 2× Doppler or denser pilots.
3. **A precision study that justifies FP8.** E4M3 weights and activations cost
   **+1.8 % BER**, and on the same layer FP8 is **9.6 dB** more accurate than a
   global-scale INT8 datapath.
4. **A bit-exact hardware path.** An 8×8×32 MAC array is verified against an
   independent int32 reference on 4.1M random MACs, and against the *trained
   model's own weights* on 7.7M MACs — zero mismatches in both. An E4M3
   multiplier matches its software reference on **all 65,536 input pairs**.
   The softmax/weighted-sum attention tile is bit-exact in three RTL forms (a
   parallel verification reference, a 1-MAC serialized correctness vehicle, and
   a 64-MAC lane-parallel form at 22 cycles/window).
   Rounding bugs that broke 7 of 200,000 requantisations and 660 of 65,536
   products were found and fixed by the same testbenches.
5. **A first-order compute budget**: 57,664 MAC/RE → **42.3 TMAC/s ≈ 85 TOPS**
   at 273 PRB, 8 streams, 2,000 slots/s.

We are explicit about what is *not* shown: no fabricated silicon, no measured
Fmax or power (no OpenSTA/OpenLane on the development machine), QPSK link-level
data with the higher-order extensions of §6.2, and a CNN proxy in place of the
final attention block. sky130 *area* is measured; timing is not.

---

## 1. Introduction

The ITU-R IMT-2030 framework sets the 6G target set — 100 Gbit/s peak, 10 Mbit/s
experienced, sub-millisecond user-plane latency, and AI-native operation as an
explicit design principle [R1, R2]. 3GPP's first 6G RAN study (TR 38.914/38.960)
and the Release 21 timeline put normative 6G work in the 2027–2029 window [R3,
R4]; the AI-RAN Alliance is now a 3GPP market-representation partner [R5]. The
practical consequence for a baseband team is that **the receive chain must run
learned kernels inside the slot budget**, not in a non-real-time side path. The
measured dApp interface work in [R8] quantifies how tight that is.

Two families of design exist in the literature. End-to-end receivers replace the
whole chain with one network [R14, R19]; they win in simulation but are hard to
qualify, expensive per resource element, and lose the interpretability that
operators require. **Modular** receivers keep classical blocks and learn one
stage [R11, R12, R16]. AERA-1 is modular, and specifically targets the stage
where sparse-pilot NR systems lose the most: channel estimation and
interpolation.

The key modelling decision is to **not learn the bits directly**. Section 5 shows
why: the learning signal is the channel itself, which is known in simulation and
is a far cleaner target than a quantised LLR.

## 2. System model

We use a link-level NR-like waveform: 256-point FFT, 32-sample cyclic prefix,
180 active subcarriers at 30 kHz SCS, 14 OFDM symbols per slot, QPSK. The channel
is a 6-tap exponential power-delay profile with Jakes-style time variation at
200 Hz Doppler — i.e. frequency-selective fading with realistic inter-symbol
correlation. Pilots are sparse (`pilot_sc = 12`, a single pilot symbol), the
regime where linear interpolation is weakest.

Two receivers are compared at the same noise variance:

- **Baseline** — least-squares channel estimate at pilots, linear interpolation
  in frequency and time, then an exact MMSE demapper:
  `L = 2√2 · (H*y/|H|²) / (σ²/|H|²)`.
- **AERA-1** — the same demapper, but driven by a corrected channel estimate
  `Ĥ = H_LS + Δ(H_LS, y, pilots, SNR)`, where `Δ` is a residual CNN.

Because both use the same demapper, any BER difference is attributable to the
estimator alone. That is deliberate: it makes the comparison falsifiable.

### Sanity anchors

A model that does not reproduce theory cannot demonstrate a gain over it. Three
checks:

- **Noiseless round trip is bit-exact** (BER 0 on data REs): waveform, pilot
  labelling and LLR sign convention are correct.
- **Perfect-CSI QPSK at 20 dB gives 4.97e-3**, matching the textbook Rayleigh
  `1/(2γ̄) = 5.0e-3` — an error floor would have indicated a bug.
- **LS+MMSE is ≈4× worse than perfect CSI at 20 dB** (2.0e-2 vs 5.0e-3), so
  there is genuine headroom for an estimator to recover.

## 3. Architecture

AERA-1 is a receive tile, not a full SoC:

```
 64 RX antennas
      │  antenna compression (spatial → 8 streams)
      ▼
   OFDM demod  ──►  feature pack  ──►  learned estimator  ──►  MMSE demapper  ──► LLR
   (FFT, CP)         (8 planes)         (residual CNN)         (closed form)      │
      ▲                                                                           ▼
      └──────────────────────────── slot pipeline (0.5 ms) ──────────────────►  LDPC
```

The eight feature planes are `y_I, y_Q, Ĥ_I, Ĥ_Q, Ĥ_pilot,I, Ĥ_pilot,Q, pilot-mask,
SNR`. They are normalised per frame, which is what makes the network independent
of absolute receive power — important for a real AGC.

Design targets at the full design point (273 PRB, 8 streams, 2,000 slots/s):
366,912 RE per slot, 734 M RE/s. With 57,664 MAC/RE that is 42.3 TMAC/s ≈
**85 TOPS** in FP8. One 8×8 tile at 1.5 GHz sustains 96 GMAC/s, so real time
needs ~441 tiles — and the point of the exercise is that this number is
computed, not asserted. The edge variant (1 stream, narrower model) is the
practical first tape-out.

## 4. Learned estimator

**Input** 8×14×180 planes. **Body** a 3-block residual CNN, width 32, dilation
1/2/4/8. **Head** a 1×1 convolution to 2 channels (Δ real, Δ imag), weights and
bias zero-initialised.

**Loss** = bit cross-entropy through a differentiable MMSE demapper
+ `λ ·` relative channel MSE against the true channel (`λ = 1`). The second term
is the important one: it supervises the *estimator* rather than hoping gradients
through a quantiser will teach it. The first term keeps the objective aligned
with what the link actually cares about.

**Training** 3,000 steps, batch 8, AdamW, cosine schedule, SNR uniform in
[0, 20] dB, 57,890 parameters. The validation BER decreased monotonically on both
probe SNRs — no instability, no test-set tuning.

The zero-initialised head is more than a trick: it guarantees the deployed
receiver is never worse than the baseline at initialisation, and in hardware it
means the block can be **bypassed** if calibration fails.

## 5. Hardware

### 5.1 MAC array

`gemm_array.sv` is an M×N×K = 8×8×32 signed INT8 array with INT32 accumulation,
one K-step per cycle, self-clearing accumulators, and a `last_k` pulse that emits
the completed tile. It sustains 64 MACs/cycle — the same throughput as a
skew-matched systolic array without the skew registers, because the array is fed
a full A-column and B-row each cycle.

### 5.2 Requantisation

`requant.sv` rounds INT32 to INT8 with an arithmetic shift, round-half-up, and
symmetric saturation. The rounding constant is added in **IW+1 bits**. This is
not a detail: adding it in IW bits wraps values just above the positive maximum
to a large negative number, which then saturates to −128 instead of +127. The
testbench found 7 such cases in 200,000 — invisible in a BER curve, fatal in a
datapath.

### 5.3 Verification methodology

Four independent layers:

1. **Random INT8** — 2,000 trials, 4.1M MACs, compared to a C++ int32 reference.
2. **Real weights** — `cosim.py` quantises the trained conv1 weights and the
   actual golden feature planes, tiles them like the hardware (8×8 tiles, K split
   into 32-deep chunks), and `tb_cosim.cpp` replays 3,780 GEMMs (7.7M MACs).
3. **FP8 multiplier** — all 65,536 E4M3 input pairs, including NaN, signed zero,
   subnormals, ties and saturation, against `fp8.py::mul_bits`.
4. **Requant** — 200,000 values spanning full range, near-boundary, and 111,773
   saturating cases.
5. **Attention** — 20,016 windows / 1.28M outputs for both the parallel reference
   and the serialized tile, plus structured edge cases.

All five report **zero mismatches**. Exhaustive enumeration earned its keep: the
first multiplier dropped the bit shifted out during significand normalisation,
which changed 660 of 65,536 results by one ULP — all near ties, and invisible to
a sampled BER run. The bit is now carried as sticky through rounding.

### 5.4 Why FP8

| Datapath | conv1 output SNR |
|---|---|
| INT8, one global activation scale | 20.6 dB |
| **FP8 E4M3** | **30.2 dB** |

A single global scale spends most of the INT8 range on a handful of activation
outliers; E4M3's exponent absorbs them. End-to-end, E4M3 weights *and*
activations cost only **+1.8 % BER** versus FP32 across 5–20 dB, well inside the
0.2 dB budget. FP8 also halves weight storage to 56.5 KiB.

### 5.5 The FP8 multiplier

`fp8_mul.sv` implements the E4M3 product in fixed-point logic: decode to a 4-bit
significand and signed exponent, multiply, normalise once, then round with
guard/sticky to nearest-even. Products below 2⁻⁶ are rounded on the 2⁻⁹
subnormal grid; above 448 they saturate; NaN and signed zero propagate. One
rounding only — no double-rounding, which matters because the array accumulates
in wider precision between multiplies.

It is verified by enumeration rather than sampling: every one of the 65,536
input pairs matches the reference. That is a stronger claim than the MAC array's
random test, and it is cheap because the input space is small enough to exhaust.

### 5.6 Windowed-attention head

The projections are GEMMs; the softmax is the piece with no other reference
implementation. `attention_head.sv` takes one head, one 8-RE window and D=8, and
does the whole inner loop in integers: `Q·Kᵀ`, a fixed-point scale, a row-max
subtraction, a 256-entry exponential LUT (Q0.8), a 1793-entry reciprocal LUT
that is exactly `floor(65536/esum)`, the weighted sum and a symmetric round to
INT8. Both LUTs are generated from the same Python module that defines the
reference, so the two cannot drift.

The reference is `chip/bittrue/attention.py`; the testbench replays 20,000
uniform-random windows plus structured edge cases (all zeros, all −128, all
+127, identical rows, one-hot) and compares every output element. Result:
**20,016 windows, 1,281,024 outputs, zero mismatches.** Three properties are
also pinned in the reference self-test: uniform scores give the column mean of
V, scaling Q and K sharpens attention, and the row maximum is exactly zero so Σe
is never zero. The reciprocal LUT is checked against integer division for every
reachable denominator in the reference self-test.

The fully parallel head is a verification reference. The synthesizable
microarchitecture, `attention_serial.sv`, processes one query at a time with a
single MAC (1,024 MACs per window, ~1 MAC/cycle). It is bit-exact on the same
20,016 windows, takes at most 1,066 cycles per window, and synthesises to
**15,068 cells / 2,020 flops**. It is a correctness vehicle, not the throughput
design; §6.4 quantifies the gap.

`attention_lanes.sv` is the throughput point: one lane per query, all eight rows
in parallel, with the 8×8 multiplier bank remapped between the score and
weighted-sum phases (64 multipliers, not 128). It is bit-exact on the same
vectors and takes **22 cycles/window** — 48× faster than the serialized form,
with 73 % multiplier utilisation; the remaining 27 % is softmax bookkeeping.

## 6. Results

| SNR | LS+MMSE BER | AERA-1 BER | ΔBER | Equivalent gain |
|---|---|---|---|---|
| 0 dB | 3.011e-1 ± 6.2e-3 | 2.743e-1 ± 6.5e-3 | −8.9 % | +0.73 dB |
| 5 dB | 1.591e-1 ± 6.2e-3 | 1.399e-1 ± 6.0e-3 | −12.0 % | +0.97 dB |
| 10 dB | 8.246e-2 ± 4.7e-3 | 6.958e-2 ± 4.1e-3 | −15.6 % | +1.10 dB |
| 15 dB | 3.818e-2 ± 2.8e-3 | 3.061e-2 ± 2.4e-3 | −19.8 % | +1.71 dB |
| 20 dB | 1.998e-2 ± 1.9e-3 | 1.569e-2 ± 1.6e-3 | −21.5 % | +1.87 dB |

150 independent channel realisations per point; errors are 1 s.e.

The gain grows with SNR because that is where interpolation error, not noise,
dominates — exactly the regime a learned estimator should own. At low SNR the
two receivers converge, which is the correct physical behaviour and a good sign
that the gain is real rather than an artefact.

### 6.1 Robustness to channel mismatch

Trained at 200 Hz Doppler, evaluated off-nominal (120 frames; ± is 1 s.e. of the
paired per-frame difference):

| Condition | 15 dB | 20 dB |
|---|---|---|
| nominal | +18.2 % ± 2.2 | +19.1 % ± 3.3 |
| 2× Doppler (400 Hz) | +13.3 % ± 1.2 | +12.7 % ± 1.4 |
| slow fade (50 Hz) | +12.3 % ± 2.6 | +3.2 % ± 4.2 |
| denser pilots (sc 6) | +20.5 % ± 2.4 | +22.4 % ± 3.7 |

The gain never reverses. It is smallest where the channel is much slower than
training (interpolation is already near-optimal there, so the gain is consistent
with zero) and largest with denser pilots. A domain-randomised retrain that drew
Doppler per frame from {50, 100, 200, 400} Hz was worse at all eight points and
was discarded: capacity, not training diversity, is the binding constraint.

### 6.2 Modulation generality (16/64/256-QAM)

The checkpoint is trained on QPSK but estimates the *channel*, not the symbol.
To test that this is not a QPSK shortcut, the same checkpoint is evaluated on
Gray-coded 16-QAM data with QPSK pilots and a max-log ML demapper given the
estimated channel (`chip/model/qam.py`, 60 frames, paired):

| SNR | LS+MMSE BER | AERA-1 BER | ΔBER | Equivalent gain |
|---|---|---|---|---|
| 5 dB | 2.742e-01 | 2.605e-01 | −5.0 % | +0.57 dB |
| 10 dB | 1.750e-01 | 1.634e-01 | −6.6 % | +0.63 dB |
| 15 dB | 1.018e-01 | 9.225e-02 | −9.4 % | +1.03 dB |
| 20 dB | 6.305e-02 | 5.682e-02 | −9.9 % | +1.08 dB |

The gain holds and keeps the same shape (larger where interpolation error
dominates). It shrinks with higher-order QAM: the same weights give
+0.45/+0.40/+0.61/+0.80 dB on 64-QAM at 5/10/15/20 dB, and on 256-QAM +0.72 dB
at 20 dB but −0.88 dB at 25 dB and −5.94 dB at 30 dB. Off the trained pilot
pattern (denser pilots) they are worse for high-order QAM even though QPSK
improves under the same change: −1.20 dB (64-QAM, 20 dB), −9.49 dB (256-QAM,
30 dB).

The mechanism follows from the residual formulation in §4 and the robustness
result in §6.1. With a single pilot symbol the LS error is
dominated by unmodelled time variation, and a learned post-filter helps only
while its bias is smaller than the decision margin. That margin scales with the
constellation spacing, so the same bias is harmless for QPSK, visible for
16-QAM, and fatal for 256-QAM. The defensible claim is therefore narrower than
"modulation-agnostic": **the architecture is modulation-agnostic; the shipped
weights support QPSK and 16-QAM, give a reduced gain on 64-QAM, and should not
be deployed on 256-QAM without retraining.**

### 6.3 Coded BER

A rate-1/2, K=7 convolutional code (soft Viterbi) stands in for LDPC to test
whether the estimator gain survives FEC. It is not 5G LDPC, but it has a known
AWGN curve and isolates the estimator's effect.

| SNR | BER LS | BER neural | ΔBER | BLER LS → neural |
|---|---|---|---|---|
| 0 dB | 3.696e-1 | 3.324e-1 | +10.1 % | 1.000 → 1.000 |
| 4 dB | 2.044e-1 | 1.708e-1 | +16.5 % | 1.000 → 1.000 |
| 8 dB | 8.529e-2 | 6.361e-2 | +25.4 % | 0.913 → 0.867 |
| 12 dB | 3.225e-2 | 2.257e-2 | +30.0 % | 0.773 → 0.720 |

The relative gain **grows** after decoding (+10 % at 0 dB to +30 % at 12 dB),
because fewer unreliable bits reach the decoder. BLER improves in the same
direction but only modestly: one codeword spans one slot, so a deep fade
corrupts a burst the code cannot average out.

Interleaving one codeword over four slots (independent fades, an ideal
interleaver) closes much of that gap. At 10 and 12 dB the paired BER gain rises
to **+41 % and +48 %** and BLER improves 0.850→0.717 and 0.617→0.550; at 6–8 dB
the raw BER is still above the code's waterfall and BLER stays near 0.9. With a
single common channel instead of independent fades the coded BER floors at
5.7e-2 rather than 1.4e-2 at 12 dB and BLER barely moves, so the larger gain is
fade diversity doing its job, not a change in the estimator. Real slots at
200 Hz Doppler are correlated, so the independent-fade result is an upper bound.

### 6.4 Throughput, not just latency

A cycle count is only half a hardware result. At the frozen design point the
receiver needs **91.7 M attention windows/s** (410 windows per stream-symbol × 8
streams × 28,000 symbols/s). The serialized tile does 1,024 MACs per window with
a single multiplier: at 1 GHz that is 0.94 M windows/s, **98× short**. It meets
latency easily — 1.07 µs of a 35.7 µs symbol — but it is a correctness vehicle,
not a throughput design.

The lane-parallel tile keeps all 1,024 MACs but issues 64 at a time: 22 cycles
per window, of which 16 are MAC cycles. At 1 GHz that is **45.5 M windows/s**,
2.0× short, so two instances at 1.01 GHz (or one at 2.02 GHz) cover the workload.
On measured sky130 area that is 2 × 0.686 = 1.37 mm², versus 11.9 mm² for the
~98 serialized tiles the same throughput would need — 8.7× less silicon. The same
22-cycle schedule applied to the d=32, 4-head point (16,384 MAC/window) puts
16,384 MACs on a 1,024-MAC array in 16 cycles plus the 6 bookkeeping cycles, i.e.
**one array at 2.02 GHz** meets 91.7 M windows/s. These are arithmetic from
measured cycle counts, not a measured 1,024-MAC pipeline; widening the bank is
the next RTL step.

### 6.5 Pilot corruption

A receiver that only works on a clean pilot grid is not deployable, so we corrupt
the pilots and hand both receivers the same observations: additive complex
Gaussian pilot noise, and nulling a contiguous band of pilot subcarriers.

| Attack (15 dB) | LS+MMSE | Neural | ΔBER |
|---|---|---|---|
| clean | 3.698e-2 | 2.873e-2 | +22.3 % |
| pilot noise 0.3×RMS | 5.839e-2 | 4.249e-2 | +27.2 % |
| pilot noise 1.0×RMS | 1.764e-1 | 1.259e-1 | +28.6 % |
| 10 % band nulled | 7.186e-2 | 4.429e-2 | +38.4 % |
| 30 % band nulled | 1.357e-1 | 1.146e-1 | +15.5 % |

The learned estimator is **not** the more fragile one: it keeps a 15–38 % BER
advantage under attack, and at 20 dB the ordering is unchanged. Heavy nulling
costs it some of its edge. These are random and structured attacks, not
worst-case adversarial examples, so this is evidence of robustness, not a
certificate.

Synthesis (Yosys, generic cells): **67,416 cells** for the MAC array and
**15,068 cells** for the serialized attention tile, with 4,097 + 2,020 flops and
0 problems. The lane-parallel tile is **106,660 cells / 4,704 flops**, 7.1× the
serialized form; the LUT-time-shared variant is **97,209 cells / 4,710 flops**.
That second number matters: sharing exp and reciprocal logic saves only 8.9 % of
cells for 40 instead of 22 cycles, so replicated LUTs are a minor cost, not the
area driver. Mapped onto sky130 HD the MAC array and serialized tile measure
**500,251 µm² + 121,121 µm² = 0.621 mm²**, 27.9 % of it sequential; the
lane-parallel tile measures **686,372 µm² = 0.686 mm²** (83,413 cells, 21.5 %
sequential) and the time-shared variant **636,372 µm² = 0.636 mm²** (75,398
cells, 23.3 % sequential). Both lane rows use the reduced ABC script (`FAST=1`)
because the default mapping did not finish in practical time, so they are upper
bounds; area × time is 69 % worse for the time-shared tile. Those areas are
measured with `stat -liberty`; Fmax and power are not, because no
OpenSTA/OpenLane flow is installed here. No 5 nm area is claimed.

## 7. Threats to validity

- **Simulated channel only.** No field data, no measured channel sounder.
  Adversarial sensitivity [R18] is probed only with random pilot noise and
  structured pilot nulling (§6.5), not with optimised worst-case examples.
- **Coded numbers use a stand-in code.** The rate-1/2 K=7 convolutional code is
  not LDPC. Single-slot BLER is pessimistic; the 4-slot interleaved run assumes
  independent per-slot fades (an ideal interleaver, hence an upper bound). The
  BER trend is the transferable result, not the absolute BLER.
- **Limited modulation coverage.** The gain transfers to 16-QAM (+0.6–1.1 dB)
  and, smaller, to 64-QAM (+0.4–0.8 dB) on the trained pilot pattern. On 256-QAM
  it reverses at 25–30 dB, and off the training pilot pattern it is worse for
  high-order QAM (§6.2). Coded BLER (HARQ, LDPC) is not measured.
- **CNN proxy.** The deployed block is windowed attention (`d=32, W=8`), which is
  cheaper (24,576 vs 57,664 MAC/RE) and has a larger receptive field. The BER
  result transfers; the area number does not.
- **No timing/power.** sky130 area is measured; Fmax and power are not, because
  no OpenSTA/OpenLane flow is installed. Cell counts are exact.
- **Small model, short training.** 3,000 steps on a laptop. The trend was still
  improving; a longer schedule or a larger width would likely widen the gap.

## 8. Related work

End-to-end and modular neural receivers [R11, R12, R14, R19]; sparse-pilot
estimation with attention [R16]; microformat quantisation for MU-MIMO receivers
[R13], which independently motivates FP8; parameter-efficiency studies [R15];
and weight-configuration/real-time deployment work [R17]. AERA-1 differs in
emphasising a *residual* estimator that is provably no worse than its classical
baseline, and in carrying the design to bit-exact RTL and synthesis.

## 9. Conclusion

The interesting result is not that a neural network can beat LS+MMSE. It is that
a **56 KiB correction network** (57,890 parameters, 56.5 KiB at FP8) recovers
about a third of the 4× gap between LS+MMSE and perfect CSI, survives FP8 quantisation
at a 1.8 % BER cost, and maps onto a verified MAC array plus a bit-exact
windowed-attention tile. That is the shape of a block you could actually put in
a 6G receive chain: small, bypassable, exact where it matters, learned where it
helps.

Next: retraining with a bias constraint for high-order QAM, LDPC with cross-slot
interleaving, and sky130 timing closure on the GPU host.

---

## References

- [R1] ITU-R M.2160, *IMT-2030 Framework*.
- [R2] ITU-R WP 5D, IMT-2030 (M.2576/2577/2578, timeline, scenarios, KPIs).
- [R3] 3GPP, *First 6G RAN study* (TR 38.914, TR 38.960).
- [R4] 3GPP, *Timeline for Release 21*.
- [R5] 3GPP, *AI-RAN Alliance joins as market-representation partner*.
- [R8] O'Shea et al., "Real-Time dApps for AI-RAN: Measured Interface Requirements
  for Inline PHY and Slot-Level Control," arXiv:2609.07805.
- [R11] Chen et al., "Digital Twin-Driven Site-Specific Neural Receiver for 5G NR
  on NVIDIA DGX Spark," arXiv:2611.13490.
- [R12] Kou & Shen, "SWAN-Rx: Efficient and Bandwidth-Scalable Neural Reception
  for MIMO-OFDM," arXiv:2611.20058.
- [R13] Yellapragada et al., "Floating-Point Microformat Quantization and Pruning
  for Efficient MU-MIMO Neural Receivers," arXiv:2609.31177.
- [R14] Martinez Alonso et al., "Energy Efficient End-to-End MIMO Wireless
  Autoencoder based on Spatio-Temporal Projection," arXiv:2611.36223.
- [R15] Ertan et al., "Common-Loss Parameter-Efficiency Analysis of MLP and KAN
  Neural Receivers," arXiv:2609.25847.
- [R16] Norouzi et al., "PARGAR: Pilot-Aware Graph Attention for Sparse-Pilot
  Neural OFDM Receivers," arXiv:2611.06432.
- [R17] Khan et al., "Telling Neural Network What We Know: Weight Configuration
  for Real-Time Neural Receivers," arXiv:2610.31210.
- [R18] Saini et al., "On the Adversarial Vulnerability of Neural Receivers with
  Unrolled LDPC Decoders," arXiv:2610.30345.
- [R19] Wang et al., "End-to-End SIP-OFDM Neural Transceiver with Dual-Axis
  Time-Frequency Token Mixing," arXiv:2612.01297.
