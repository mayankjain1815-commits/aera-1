# AERA-1 — measured results

Everything below is produced by `./scripts/reproduce.sh`. Numbers are from a
MacBook Pro (M1 Pro, 16-core), Yosys 0.71 and Verilator 5.054, 6 Dec 2026.

> Status: **model, bit-true reference, RTL (incl. FP8 multiplier) and synthesis
> complete.** The attention block in RTL, sky130 area/timing and the paper are the
> remaining week-2/3 items (see `ROADMAP.md`).

---

## 1. Link-level performance

Channel: frequency-selective Rayleigh (6-tap exponential PDP), 200 Hz Doppler,
30 kHz SCS, QPSK, **sparse pilots** (`pilot_sc = 12`, symbol 2 only) — the regime
where linear interpolation is weak and a learned estimator has room to work.

```bash
./.venv/bin/python chip/model/nr_neural_rx.py eval --snrs 0 5 10 15 20 --frames 150
```

| SNR | LS+MMSE baseline BER | Neural receiver BER | ΔBER | Equivalent gain |
|---|---|---|---|---|
| 0 dB  | 3.0113e-01 ± 6.2e-03 | 2.7434e-01 ± 6.5e-03 | −8.9 %  | **+0.73 dB** |
| 5 dB  | 1.5905e-01 ± 6.2e-03 | 1.3994e-01 ± 6.0e-03 | −12.0 % | **+0.97 dB** |
| 10 dB | 8.2455e-02 ± 4.7e-03 | 6.9576e-02 ± 4.1e-03 | −15.6 % | **+1.10 dB** |
| 15 dB | 3.8182e-02 ± 2.8e-03 | 3.0607e-02 ± 2.4e-03 | −19.8 % | **+1.71 dB** |
| 20 dB | 1.9980e-02 ± 1.9e-03 | 1.5691e-02 ± 1.6e-03 | −21.5 % | **+1.87 dB** |

Errors are 1 s.e. over 150 independent channel realisations. Gate **G2 (≥ 1 dB
gain) is met from 10 dB upward**, the operating range of a dense urban 6G cell;
at the top of the range the learned estimator is **21 % better in BER**. At low
SNR the two receivers converge, which is expected: there the noise, not the
interpolation error, dominates.

> Method note: an earlier 40-frame run gave the same trend but individual points
> moved by up to 30 %, because per-frame BER is heavy-tailed (deep fades dominate
> the average). The table above uses 150 frames and reports the standard error;
> any single-point comparison at fewer frames should be treated as indicative.

Sanity anchors that make these numbers believable:

- **Noiseless round trip is bit-exact** (BER 0 on data REs), so the waveform,
  pilot labelling and LLR sign convention are correct.
- **Perfect-CSI QPSK at 20 dB gives 4.97e-3**, matching the textbook
  `1/(2γ̄) = 5.0e-3` Rayleigh law — not an error floor. The model reproduces
  theory to within 1 %.
- **Headroom is real:** at 20 dB, LS+MMSE is **≈4× worse than perfect CSI**
  (2.0e-2 vs 5.0e-3). The network recovers about 30 % of that gap, which is the
  honest way to read the +1.9 dB.

These are not prose claims that could drift: `chip/model/test_model.py` locks all
of them — plus the residual-identity property and the FP8 properties — as five
passing invariant tests.

### Channel mismatch (robustness)

The model is trained at 200 Hz Doppler with `pilot_sc = 12`. Deployment will not
match training exactly, so the same receiver is evaluated off-nominal
(`chip/model/robustness.py`, 120 frames per point):

| Condition | SNR | Baseline BER | Neural BER | ΔBER (paired) |
|---|---|---|---|---|
| nominal (fd 200, sc 12) | 15 dB | 3.692e-02 | 3.020e-02 | +18.2 % ± 2.2 |
| nominal (fd 200, sc 12) | 20 dB | 1.964e-02 | 1.588e-02 | +19.1 % ± 3.3 |
| 2× Doppler (fd 400) | 15 dB | 6.864e-02 | 5.948e-02 | +13.3 % ± 1.2 |
| 2× Doppler (fd 400) | 20 dB | 5.321e-02 | 4.646e-02 | +12.7 % ± 1.4 |
| slow fade (fd 50) | 15 dB | 2.807e-02 | 2.461e-02 | +12.3 % ± 2.6 |
| slow fade (fd 50) | 20 dB | 1.085e-02 | 1.051e-02 | +3.2 % ± 4.2 |
| denser pilots (sc 6) | 15 dB | 3.584e-02 | 2.850e-02 | +20.5 % ± 2.4 |
| denser pilots (sc 6) | 20 dB | 1.895e-02 | 1.470e-02 | +22.4 % ± 3.7 |

Errors are 1 s.e. of the **paired** per-frame difference (both receivers see the
same frames), which is the right estimator here and 3–5× tighter than treating
the two runs as independent.

**The gain never reverses.** It is smallest (+3.2 % ± 4.2, i.e. consistent with
zero) when the channel is much slower than training, where simple interpolation
is already near-optimal and the network has little to add; it is largest with
denser pilots, which is the regime the estimator is best matched to. Under 2×
Doppler the absolute BER doubles for *both* receivers, but the relative gain holds.

We also tried to remove the slow-fade weakness by domain randomisation: retraining
with Doppler drawn uniformly from {50, 100, 200, 400} Hz per frame. It was **worse
at every one of the eight conditions** above, so it was discarded. The binding
constraint is model capacity, not training diversity — a useful negative result,
and the reason the shipped checkpoint is the specialised one.

### Modulation generality: 16-QAM

The checkpoint is trained on QPSK. The network estimates a *channel*, so it
should not care what the data symbols are. `chip/model/qam.py` tests that claim
directly: Gray-coded 16-QAM data, QPSK pilots (so the LS estimate and the network
input are byte-identical to the QPSK run), and a max-log ML demapper with the
estimated channel. A self-test confirms the generic ML rule reproduces the QPSK
baseline's decisions exactly, so the comparison isolates the estimator.

```
./.venv/bin/python chip/model/qam.py --snrs 5 10 15 20 --frames 60
```

| SNR | LS+MMSE baseline | Neural receiver | ΔBER (paired) | Equivalent gain |
|---|---|---|---|---|
| 5 dB  | 2.742e-01 | 2.605e-01 | +5.0 % ± 0.5 | **+0.57 dB** |
| 10 dB | 1.750e-01 | 1.634e-01 | +6.6 % ± 0.8 | **+0.63 dB** |
| 15 dB | 1.018e-01 | 9.225e-02 | +9.4 % ± 1.3 | **+1.03 dB** |
| 20 dB | 6.305e-02 | 5.682e-02 | +9.9 % ± 1.9 | **+1.08 dB** |

The gain survives a 2-bit-per-symbol constellation and keeps the same shape —
small at low SNR, growing past +1 dB where interpolation error dominates. The
absolute BER is higher than QPSK because 16-QAM is 4× more sensitive to channel
error, but the *relative* recovery of the estimator is intact. That is the
strongest evidence that the model learned channel structure rather than a QPSK
shortcut.

### Modulation generality: 64-QAM and 256-QAM

The architecture estimates a *channel*, so in principle the data constellation is
irrelevant. The **trained weights** are not: the gain shrinks as the constellation
tightens, and it reverses for 256-QAM. Same checkpoint, same sparse deployment
pilots (`pilot_sc=12`, symbol 2), Gray-coded data, max-log ML demapper, 60 frames.

```
./.venv/bin/python chip/model/qam.py --mod 64  --frames 60 --snrs 5 10 15 20
./.venv/bin/python chip/model/qam.py --mod 256 --frames 60 --snrs 20 25 30
```

| 64-QAM SNR | LS+MMSE | Neural | ΔBER (paired) | Equivalent gain |
|---|---|---|---|---|
| 5 dB  | 3.538e-01 | 3.454e-01 | +2.4 % ± 0.3 | +0.45 dB |
| 10 dB | 2.699e-01 | 2.625e-01 | +2.8 % ± 0.6 | +0.40 dB |
| 15 dB | 1.904e-01 | 1.822e-01 | +4.3 % ± 0.9 | +0.61 dB |
| 20 dB | 1.324e-01 | 1.250e-01 | +5.6 % ± 1.3 | +0.80 dB |

| 256-QAM SNR | LS+MMSE | Neural | ΔBER (paired) | Equivalent gain |
|---|---|---|---|---|
| 20 dB | 2.008e-01 | 1.950e-01 | +2.9 % ± 0.9 | +0.72 dB |
| 25 dB | 1.640e-01 | 1.700e-01 | −3.6 % ± 1.2 | −0.88 dB |
| 30 dB | 1.447e-01 | 1.704e-01 | −17.8 % ± 1.6 | −5.94 dB |

Two mechanisms explain this, and both are measurable.

1. **The pilot pattern, not thermal noise, sets the floor.** With one pilot
   symbol, LS holds the channel constant in time across 14 symbols; at 200 Hz
   Doppler that is ≈0.6 rad of unmodelled phase. In a separate 40-frame
   perfect-CSI diagnostic (seed 77), BER is 1.9e-2 (16-QAM, 20 dB), 4.6e-2
   (64-QAM, 20 dB) and 2.3e-2 (256-QAM, 30 dB), versus LS+ML 6.7e-2 / 1.15e-1 /
   1.53e-1. The headroom is real, but it is *interpolation error*; the network
   can only remove it while its output bias stays below the decision margin.
2. **The margin shrinks with modulation order.** Off the trained pilot pattern
   (denser pilots, `pilot_sc=6`, symbols 2 and 11) the same weights are *worse*
   for high-order QAM, even though QPSK improves under the same change (§1):

| Off-pattern (dense pilots) | LS+MMSE | Neural | ΔBER (paired) | Equivalent gain |
|---|---|---|---|---|
| 64-QAM, 20 dB  | 8.043e-02 | 9.425e-02 | −17.2 % ± 1.9 | −1.20 dB |
| 256-QAM, 20 dB | 1.419e-01 | 1.586e-01 | −11.7 % ± 1.4 | −0.92 dB |
| 256-QAM, 25 dB | 7.754e-02 | 1.301e-01 | −67.9 % ± 2.5 | −4.28 dB |
| 256-QAM, 30 dB | 3.776e-02 | 1.335e-01 | −253.5 % ± 6.2 | −9.49 dB |

The estimator's bias is negligible against QPSK decision boundaries but exceeds
the margin of 64/256-QAM. "Modulation-agnostic" therefore describes the
**architecture**, not this checkpoint. The defensible deployment statement is:
QPSK and 16-QAM are supported by the shipped weights; 64-QAM keeps a smaller
positive gain on the trained pilot pattern; 256-QAM, and any pilot-pattern
change at high order, need retraining or an explicit bias constraint. This is a
negative result and it narrows the claim.

### Coded BER (does the gain survive FEC?)

Uncoded BER is the right metric for comparing channel estimators, but a receiver
ships with FEC. The question is whether a +0.7…1.9 dB estimator gain still buys
anything after decoding. `chip/model/coded.py` maps a rate-1/2, K=7 convolutional
code (G1=0o133, G2=0o171) onto one slot and decodes with soft Viterbi. This is a
stand-in with a known AWGN curve, not 5G LDPC; it isolates the estimator's effect
from code-specific behaviour.

```bash
./.venv/bin/python chip/model/coded.py --frames 100 --snrs 0 2 4 6
./.venv/bin/python chip/model/coded.py --frames 150 --snrs 8 10 12
```

| SNR | BER LS | BER neural | ΔBER | BLER LS | BLER neural |
|---|---|---|---|---|---|
| 0 dB  | 3.696e-01 | 3.324e-01 | +10.1 % | 1.000 | 1.000 |
| 2 dB  | 2.840e-01 | 2.481e-01 | +12.7 % | 1.000 | 1.000 |
| 4 dB  | 2.044e-01 | 1.708e-01 | +16.5 % | 1.000 | 1.000 |
| 6 dB  | 1.333e-01 | 1.040e-01 | +22.0 % | 0.980 | 0.980 |
| 8 dB  | 8.529e-02 | 6.361e-02 | +25.4 % | 0.913 | 0.867 |
| 10 dB | 5.270e-02 | 3.884e-02 | +26.3 % | 0.867 | 0.807 |
| 12 dB | 3.225e-02 | 2.257e-02 | +30.0 % | 0.773 | 0.720 |

The **relative** gain is preserved and grows after decoding: the estimator's
lower input BER feeds the Viterbi decoder fewer unreliable bits, so the
percentage improvement is larger than uncoded (+10 % at 0 dB rising to +30 % at
12 dB). BLER improves in the same direction but only modestly (0.913→0.867 at
8 dB), because one codeword spans one slot: a deep fade corrupts a burst that the
code cannot average out. Closing that needs cross-slot interleaving or LDPC, and
is out of scope for this revision. The honest claim is **estimator BER gain
survives FEC; block-level gain is real but limited by the single-slot codeword.**

**Cross-slot interleaving.** The single-slot codeword is the pessimistic case, so
`coded.py --slots 4` block-interleaves one codeword over four slots (ideal
independent fades per slot):

| SNR | BER LS | BER NN | ΔBER | BLER LS → NN |
|---|---|---|---|---|
| 6 dB | 1.363e-01 | 8.927e-02 | +34.5 % | 0.983 → 0.967 |
| 8 dB | 6.436e-02 | 3.980e-02 | +38.2 % | 0.950 → 0.883 |
| 10 dB | 2.802e-02 | 1.644e-02 | +41.3 % | 0.850 → 0.717 |
| 12 dB | 1.417e-02 | 7.320e-03 | +48.3 % | 0.617 → 0.550 |

At 6–8 dB the raw BER (~10⁻¹) is still above the code's waterfall, so BLER sits
near 0.9 whatever the estimator does. From 10 dB the code bites: the paired gain
reaches **+41–48 %** and BLER improves 0.85→0.72. The counterfactual is
informative — with a *single common channel* for all four slots (no fade
diversity) the coded BER floors at 5.7e-2 instead of 1.4e-2 at 12 dB and BLER
barely moves, while the neural gain stays ~+20 %. So the larger coded gain needs
fade diversity; the estimator gain itself does not. Caveat: the per-slot fades
here are independent, which is an ideal interleaver; real 200 Hz slots are
correlated, so this is an upper bound. Log: `notes/coded-interleave-2026-12-08.log`.

### Pilot corruption (the security gate)

Neural receivers are known to be adversarially sensitive, so `chip/model/perturb.py`
corrupts the *pilot* grid and gives the identical corrupted observations to both
receivers. Two attacks: additive complex Gaussian pilot noise scaled to the
pilot RMS, and nulling a contiguous fraction of pilot subcarriers (partial-band
jamming). 60 frames per point, paired.

| Attack | Amount | LS+MMSE BER | Neural BER | ΔBER |
|---|---|---|---|---|
| clean | — | 3.698e-02 | 2.873e-02 | +22.3 % |
| pilot noise | 0.10 | 4.021e-02 | 3.032e-02 | +24.6 % ± 3.2 |
| pilot noise | 0.30 | 5.839e-02 | 4.249e-02 | +27.2 % ± 2.7 |
| pilot noise | 1.00 | 1.764e-01 | 1.259e-01 | +28.6 % ± 2.1 |
| nulled band | 10 % | 7.186e-02 | 4.429e-02 | +38.4 % ± 2.8 |
| nulled band | 30 % | 1.357e-01 | 1.146e-01 | +15.5 % ± 3.3 |

The learned estimator degrades **less** than LS+MMSE under every attack in this
sweep (the relative gain grows from +22 % clean to +25–38 % under noise/nulling;
heavy nulling gives back some of it, +15.5 %). That is a genuinely positive
robustness result, but it is *not* a worst-case guarantee: these are random and
structured attacks on the pilots, not optimised adversarial examples. At 20 dB
the picture is the same (clean +26.7 %, pilot noise +28–32 %, 10 % nulling
+42.5 %, 30 % nulling +15.5 %); logs in `notes/perturb-*.log`.

### What the receiver actually is

The network predicts a **correction to the LS channel estimate** and keeps the
exact MMSE demapper. The output head is zero-initialised, so at step 0 it is
bit-identical to the baseline and can only improve. Loss = bit cross-entropy
(differentiable MMSE demapper) + 1.0 × relative channel MSE against the true
channel, which is known in simulation.

Hardware consequence: the demapper stays exact and cheap (a complex multiply and
a reciprocal); the network replaces only the interpolator/denoiser. That is much
smaller than an end-to-end LLR network, and it is what makes the block fit an
inline per-slot budget.

## 2. Compute budget (measured from the trained checkpoint)

`chip/model/budget.py`:

```
model: width 32 depth 3 cin 8 -> 57,664 MAC/RE

design point        273 PRB, 8 streams, 2000 slots/s
RE per slot         366,912
RE per second       734 M
compute             42.3 TMAC/s  =  85 TOPS (FP8)

8x8 tile            64 MAC/cycle @ 1.5 GHz = 96 GMAC/s
tiles for real time 441
one 8x8 tile/slot   220.4 ms  (budget 0.5 ms)
```

Two honest observations:

1. The CNN proxy is **2.3× heavier** than the windowed-attention block in
   `ARCHITECTURE.md` (57,664 vs 24,576 MAC/RE). Convolution with a 32×32 channel
   mix is expensive; bounded attention with `d=32, W=8` is cheaper. The BER result
   transfers; the area number must come from the attention implementation.
2. One 8×8 tile is **~440× too slow** for a 0.5 ms slot. The 8×8 array is a
   *functional* prototype that proves the datapath bit-exactly — it is not the
   real-time machine. Real time needs ~441 of them, or a wider array: 32×32 tiles
   cut the count 16×.

The edge variant in the architecture (1 stream, `d=16`) is the practical
bring-up target and is where the design should first be taped out.

## 3. Bit-true FP8 (E4M3) — gate G3

`chip/bittrue/fp8.py` — ONNX/OCP E4M3FN: 1 sign, 4 exponent (bias 7), 3 mantissa,
finite range ±448, `0x7F/0xFF` = NaN, subnormals to 2⁻⁹.

- Selftest: representable values survive exactly; saturation at ±448; round-to-
  nearest verified; bit round-trip stable.
- Quantisation uses a 128-entry magnitude ROM plus midpoints — no floating point
  in the comparison loop, which is what the RTL needs.

Impact of quantisation (`chip/bittrue/eval_fp8.py`, 40 frames):

| SNR | baseline | FP32 | weights FP8 | weights+activations FP8 |
|---|---|---|---|---|
| 5 dB  | 1.7714e-01 | 1.5084e-01 | 1.5092e-01 | 1.5144e-01 |
| 15 dB | 3.5030e-02 | 2.6028e-02 | 2.6193e-02 | 2.6193e-02 |
| 20 dB | 1.7485e-02 | 1.2745e-02 | 1.2954e-02 | 1.2974e-02 |

**Max penalty W8A8 vs FP32: +1.8 % BER** at the same SNR — inside the 0.2 dB
gate. FP8 is free here, and it halves weight storage to **56.5 KiB** (from 226 KiB
FP32). This is the single most useful hardware result in the project: the
precision choice is validated, not assumed.

## 4. RTL

`chip/rtl/gemm_array.sv` — 8×8 parallel INT8 MAC array, INT32 accumulate,
self-clearing accumulators, one K-step per cycle.

```
make -C chip/rtl sim
checked 2000 trials (4096000 MACs), 0 mismatches
```

- 4,096,000 MAC operations, **bit-exact** against an independent int32 reference.
- Full signed range (−128…127) exercised, so overflow/rounding paths are covered.

### Gate G4 — co-simulation on the trained model

`chip/bittrue/cosim.py` quantises the **trained conv1 weights** and the **actual
golden feature planes** to INT8, tiles them exactly as the hardware would
(8 output channels × 8 pixels, K split into 32-deep chunks), and writes
`cosim_vectors.bin`. `chip/rtl/tb_cosim.cpp` replays it through Verilator:

```
make -C chip/rtl cosim
replayed 3780 real-weight GEMM cases (7741440 MACs), 0 mismatches
```

So the array is bit-exact not just on random data but on in-distribution model
data, with the real weight matrix. The same script measures what the integer
datapath costs on that layer:

| Datapath | conv1 output SNR |
|---|---|
| INT8, one global activation scale | 20.6 dB |
| **FP8 E4M3 (the architecture's choice)** | **30.2 dB** |

That 9.6 dB gap is the quantitative reason the design is FP8 rather than INT8:
a single global scale wastes the INT8 range on a few activation outliers, while
E4M3's exponent absorbs them. This is the kind of thing that is usually asserted
in an architecture doc; here it is measured.

### The FP8 multiplier itself

`chip/rtl/fp8_mul.sv` — one E4M3 multiplier: decode, 4-bit significand multiply,
single normalisation, round-to-nearest-even with guard/sticky, saturate at ±448,
NaN propagation, signed zero. It is the datapath the architecture actually needs;
the INT8 array above proves the accumulate path, this proves the precision path.

```
make -C chip/rtl sim-fp8mul
checked 65536 E4M3 products, 0 mismatches
```

That is **exhaustive** — every one of the 256×256 input pairs, including NaN,
both signed zeros, all subnormals, every tie and every saturation case — against
the Python reference `fp8.py::mul_bits`.

The exhaustive check immediately earned its keep: the first version shifted the
128…225 product right by one bit and *discarded* the shifted-out bit. That is
invisible in a random BER run (660 products in 65,536, all near ties) but wrong
by one ULP on those 660. The fix carries the bit as sticky through rounding.
This is a real hardware bug that a sampled test would likely have missed.

`chip/rtl/requant.sv` — INT32→INT8 arithmetic shift, round-half-up, symmetric
saturation with a `sat` flag.

```
make -C chip/rtl sim-requant
checked 200000 values, 0 mismatches, 111773 saturating
```

The requant testbench caught a **real bug**: adding the rounding constant in
32 bits wrapped values slightly above the positive maximum to a large negative
number, so they saturated to −128 instead of +127. The fix is one bit of
headroom (`IW+1`) before the add. This is exactly what a bit-exact testbench is
for: 7 wrong outputs in 200,000 would have been invisible in a BER curve.

### Windowed-attention head

The MAC array covers QKV and output projections. The part of the NRE with no
other verified implementation is the **softmax and weighted sum**, so that is
what `chip/rtl/attention_head.sv` implements: one head, one 8-RE window, D=8,
INT8 in and out, integer-only.

Numeric contract (`chip/bittrue/attention.py`, bit-true Python reference):

```
dot = Q·Kᵀ                              int32
q   = (dot * 91 + 128) >>> 8            scale 1/√8, round-half-up
x   = q − max_j q                       x ≤ 0
e   = EXP_LUT[min(8·(−x), 255)]         Q0.8, 256·exp(−idx/8)
p   = (e · (65536/Σe) + 128) >>> 8      Q0.8 softmax weights
out = round(Σ_j p_j·V_j / 256)          saturated int8
```

The exponential is a 256-entry LUT (generated from the same Python module, so
RTL and reference cannot drift); the softmax normaliser uses a 1793-entry
reciprocal LUT that is exactly `floor(65536/esum)` over the reachable range
`esum ∈ [256, 2048]`, so it introduces no numeric change versus a divider and
keeps synthesis tractable.

```
make -C chip/rtl sim-attention
checked 20016 attention windows (1281024 outputs), 0 mismatches
```

The vector set is 20,000 uniform-random windows plus structured edge cases
(zeros, all −128, all +127, identical rows, one-hot), and it is checked
element-by-element against the Python reference. The self-tests also pin three
properties: uniform scores give the column mean of V, doubling Q and K sharpens
attention, and the row max is always exactly zero so the exponential never
divides by zero.

`attention_head.sv` computes all eight queries in parallel and exists for
unambiguous verification. The **synthesizable microarchitecture** is
`chip/rtl/attention_serial.sv`: a single MAC, one query at a time, with the same
LUTs and rounding. It is bit-exact against the same 20,016 vectors (1.28M
outputs, 0 mismatches), performs exactly 1,024 MACs per window, and completes one
window in at most **1,066 cycles** — i.e. ~1 MAC/cycle. Yosys maps it to **15,068
cells / 2,020 flops** and sky130 measures **0.121 mm²**.

`chip/rtl/attention_lanes.sv` is the **lane-parallel** form: one lane per query,
so all eight rows run together and each cycle retires one key column (scores) or
one output column (weighted sum). The same 8×8 multiplier bank is remapped
between the two phases, so it holds **64 multipliers, not 128**. It is bit-exact
on the same 20,016 windows (0 mismatches) and takes **22 cycles/window**:
8 score columns + 6 softmax bookkeeping cycles (load, max, exp, reciprocal, p,
done) + 8 output columns. That is 1,024 MACs in 16 MAC cycles, i.e. **73 %
multiplier utilisation** — the softmax overhead is 27 % of the schedule.

The cost of that parallelism is area: the exp and reciprocal lookups are
combinational, so the default form instantiates a copy of the LUT logic per
(`row, key`) and per reciprocal. It is tempting to call that the area driver;
measurement says no. `chip/rtl/attention_lanes_ts.sv` keeps the 64-multiplier
bank but time-shares **4 exp units (16 cycles) and 2 reciprocal units (4
cycles)**. It is bit-exact on the same 20,016 windows (0 mismatches) and takes
**40 cycles/window**, yet it saves only **8.9 % of generic cells** (97,209 vs
106,660) and **7.3 % of sky130 area** (0.636 vs 0.686 mm²). Area × time is **69 %
worse** (0.636 × 40 vs 0.686 × 22). So the replicated LUTs are a ~7–9 % effect,
not the dominant cost; the lane-parallel form remains the throughput point and
the serialized form the area point. The earlier claim that LUT multiplicity
dominates was wrong and this experiment retires it.

### Throughput of the attention tile

The cycle count is a *latency* result; throughput is what deployment needs. The
frozen design point needs one window per 8 REs per stream: 273 PRB × 12 / 8 = 410
windows per stream per symbol, × 8 streams and 28,000 symbols/s → **91.7 M
windows/s**.

| Datapath | MACs/window | Windows/s @ 1 GHz | vs requirement |
|---|---|---|---|
| verified `attention_serial` (D=8, 1 head, 1 MAC/cycle) | 1,024 | 0.94 M | **98× short** |
| verified `attention_lanes` (D=8, 1 head, 64 MACs, 22 cycles) | 1,024 | 45.5 M | **2.0× short** |
| architecture point (d=32, 4 heads) on a 1,024-MAC array, scaled 22-cycle schedule | 16,384 | 45.5 M | closes at **2.02 GHz** |

The lane-parallel tile is 48× faster than the serialized one and needs only two
instances at 1.01 GHz (or one at 2.02 GHz) to meet the window rate. Area makes
the comparison sharper: meeting 91.7 M windows/s with serialized tiles takes
~98 × 0.121 = **11.9 mm²**, while two lane tiles take 2 × 0.686 = **1.37 mm²** —
8.7× less silicon for the same throughput, using the measured sky130 areas
(§5.2). The 22-cycle
schedule also fixes the wide-array projection: the d=32/4-head workload is
16,384 MACs = 16 cycles on a 1,024-MAC array, plus the same 6 bookkeeping cycles,
so one array at 2 GHz reaches 90.9 M windows/s — 0.9 % short of 91.7 M, closing
at 2.02 GHz. This is arithmetic from measured cycle counts and the frozen
parameters, not a measured 1,024-MAC pipeline. Widening the bank is the next RTL
step (`ROADMAP.md`).

A 1.07 µs window also sits 33× inside the 35.7 µs symbol budget, so latency was
never the problem; the serialized tile's 1 MAC/cycle was simply the wrong cost
point for throughput.



## 5. Synthesis

### 5.1 Generic Yosys cells

`chip/synth/synth.sh` synthesises the MAC array and both attention tiles:

```
gemm_array:       67,416 cells, 4,097 flops
attention_serial: 15,068 cells, 2,020 flops
attention_lanes: 106,660 cells, 4,704 flops
attention_lanes_ts: 97,209 cells, 4,710 flops
```

The MAC-array flops break down as 2,048 accumulator bits + 2,048 output-register
bits + one reset flop. The serialized attention tile's 2,020 flops are the Q/K/V
row registers, the score/exp/weight registers and the FSM. The lane-parallel
tile's 4,704 flops hold all eight Q rows, the 64 scores and the 64 weights; its
cell count is 7.1× the serialized tile. The LUT-time-shared variant is only
**8.9 % smaller** (97,209 cells) for 40 instead of 22 cycles, so the replicated
LUTs are a small part of the cost, not the driver (§4).

### 5.2 Real sky130 HD area

`chip/synth/sky130.sh` maps the same RTL onto the sky130 HD standard cell library
and measures area with Yosys `stat -liberty` (tt, 25 °C, 1.80 V). The liberty file
is fetched once and pinned by SHA-256.

| Block | Cells | Area (µm²) | mm² | Sequential | Cycles |
|---|---|---|---|---|---|
| `gemm_array` (8×8×32 INT8) | 55,086 | 500,251.03 | 0.500 | 112,773 (22.5 %) | 1 |
| `attention_serial` (W=8, D=8) | 11,552 | 121,121.16 | 0.121 | 60,639 (50.1 %) | ≤1,066/window |
| `attention_lanes` (W=8, D=8, fast map) | 83,413 | 686,372.04 | 0.686 | 147,383 (21.5 %) | 22/window |
| `attention_lanes_ts` (4 exp + 2 inv units, fast map) | 75,398 | 636,372.83 | 0.636 | 147,963 (23.3 %) | 40/window |
| **MAC array + serialized tile** | **66,638** | **621,372.19** | **0.621** | 173,412 (27.9 %) | |

So the MAC array plus the serialized attention tile are **0.62 mm² of sky130**,
28 % of it sequential. That is a measurement, not an estimate. The lane-parallel
tile is an alternative to the serialized one, not an addition: it measures
**0.686 mm²**, 5.7× the serialized tile and only 1.4× the MAC array, 21.5 %
sequential. Two lane tiles (1.37 mm²) deliver the 91.7 M windows/s at 1.01 GHz.
The LUT-time-shared variant measures 0.636 mm² but needs 40 cycles, so 1.37 mm²
becomes 2.55 mm² (four tiles) for the same throughput: sharing LUTs is 86 % worse
in silicon. Both lane rows use the reduced ABC script (`FAST=1`,
`chip/synth/fast_map.abc`) because the default mapping did not finish in a
practical time on this machine; the skipped
`scorr`/`dc2`/`dretime`/`fraig` steps mean the default-mapped area would be
somewhat **smaller**, so 0.686 and 0.636 mm² are upper bounds. The earlier
"~0.03 mm²
in 5 nm" figure was a first-order guess and is retired: a 130 nm number is what
the tools here can actually produce, and it is large because 4,096 accumulator
flops dominate and sky130 cells are ~30–50× the area of a 5 nm cell. A 5 nm area
is not claimed.

`sta`/Fmax and power are still **not measured**. Yosys' `sta` pass rejects cell
instances on this flow and neither OpenSTA nor OpenROAD is installed. The
remaining route is OpenLane in Docker or on the GPU host, which is the same job
that would replace the projected power number.

## 6. What is proven vs. projected

| Claim | Status |
|---|---|
| OFDM + LS/MMSE reproduce theory (Rayleigh 1/SNR slope) | **measured** |
| Learned estimator beats LS+MMSE by 0.7–1.9 dB | **measured**, table §1 |
| Learned estimator transfers to 16-QAM | **measured**, +0.6–1.1 dB (§1) |
| Learned estimator on 64-QAM, same checkpoint | **measured**, +0.4–0.8 dB on the trained pilot pattern (§1) |
| Learned estimator on 256-QAM, same checkpoint | **negative result** — +0.7 dB at 20 dB, reverses at 25–30 dB (§1) |
| Learned estimator on denser pilots, high-order QAM | **negative result** — −1.2 to −9.5 dB (§1) |
| Estimator BER gain survives FEC | **measured**, +10→+30 % coded BER over 0–12 dB (§1) |
| Coded BLER gain | **measured but limited** — single-slot codeword, 0.913→0.867 at 8 dB (§1) |
| Cross-slot interleaved coded gain | **measured** — +34→+48 % BER, BLER 0.85→0.72 at 10 dB with ideal independent fades (§1) |
| Neural estimator under pilot corruption | **measured** — degrades less than LS, +15–38 % (§1) |
| Worst-case adversarial examples | **not attempted** — random/structured attacks only (§1) |
| E4M3 costs <0.2 dB | **measured**, +1.8 % BER (§3) |
| FP8 beats global-scale INT8 by 9.6 dB on conv1 | **measured** (§4) |
| MAC array is bit-exact on random INT8 | **measured**, 4.1M MACs (§4) |
| MAC array is bit-exact on real trained weights | **measured**, 7.7M MACs (§4) |
| FP8 multiplier is bit-exact, exhaustively | **measured**, 65,536/65,536 products (§4) |
| Requant is bit-exact | **measured**, 200k values (§4) |
| Windowed-attention head is bit-exact | **measured**, 20,016 windows / 1.28M outputs (§4) |
| Serialized attention tile is bit-exact | **measured**, same 20,016 windows, ≤1,066 cycles/window (§4) |
| Lane-parallel attention tile is bit-exact | **measured**, same 20,016 windows, 22 cycles/window (§4) |
| Checkpoint provenance is pinned | **measured**, SHA-256 manifest (`neurorx.manifest.json`) |
| Design synthesises clean | **measured**, 67,416 + 15,068 + 106,660 generic cells (§5) |
| sky130 HD area | **measured**, 0.621 mm² MAC+serialized tile; **0.686 mm²** lane tile (fast map, upper bound) (§5.2) |
| Fmax / power | **projected** — no OpenSTA/OpenLane here |
| 85 TOPS at a 0.5 ms slot | **projected** — needs 441 tiles |
| Fabricated silicon | **not attempted** — out of scope, see ROADMAP |

## 7. Reproduce

```bash
./scripts/reproduce.sh
```

Runs the env check, model invariants, checkpoint provenance, FP8/attention/coded
selftests, six Verilator testbenches (INT8 array, FP8 multiplier, requant,
parallel + serialized attention, real-weight co-simulation), the BER sweep,
robustness, pilot-corruption sweep, QAM generality, coded BER, compute budget,
generic synthesis, sky130 area and the golden-vector export, in that order.
`./scripts/fast-check.sh` is the subset that runs before every commit.
