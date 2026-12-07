# 6G deep dive — standards, AI-native air interface, and what it means for silicon

Compiled 6 Dec 2026. Sources are primary (ITU-R, 3GPP, NVIDIA) plus the 2026
arXiv record; every claim below is traceable to the references at the end.

---

## 0. The one-paragraph thesis

6G is not "5G with more bandwidth." ITU-R defines it around **six usage
scenarios**, three of which did not exist in 5G: **AI and communication (AIAC)**,
**integrated sensing and communication (ISAC)**, and **ubiquitous connectivity**.
The KPI step is roughly 10–20× on peak rate, 10× on latency, and a new
centimetre-level positioning and sensing requirement. The only way to hit those
numbers inside a 0.1–1 ms budget is to move intelligence **into the PHY itself** —
neural receivers, learned precoders, AI scheduling — running **inline in the slot**,
not as an external advisory process. That is exactly where a custom accelerator
stops being optional: the arithmetic is dense, the latency is hard, and general
purpose GPUs spend most of their energy on flexibility you don't need at the edge.
Our chip should therefore be an **AI-native PHY baseband tile**, not another
general matrix multiplier.

---

## 1. The standards map (where 6G actually is as of Dec 2026)

### 1.1 ITU-R — the requirements layer
- **Recommendation ITU-R M.2160** (Nov 2023, RA-23 Dubai) is the IMT-2030
  framework: the name "6G" is formally **IMT-2030**, with six usage scenarios and
  a set of capabilities. [R1]
- **Nov 2026: SG 5 approved the three reports that make 6G evaluable:**
  - **M.2576** — minimum technical performance requirements (20 requirements)
  - **M.2577** — evaluation guidelines (3 methods, **7 test environments**,
    including new *Indoor Factory-HRLLC*, *Indoor Factory-ISAC*, *Urban Macro-ISAC*;
    extended channel models for near-field, spatial non-stationarity, ISAC)
  - **M.2578** — requirements, criteria and submission templates
  [R2]
- **Candidate technology submissions: Feb 2027 – Feb 2029.** Step 3 (submission
  and evaluation) opens **Feb 2027**; IMT-2030 workshop **12 Feb 2027, Geneva**. [R2]

So: the **requirements are frozen now**, the **technology competition starts in
two months**. Anything we design today can legitimately target the actual IMT-2030
evaluation criteria.

### 1.2 3GPP — the implementation layer
- **TR 38.914** (approved 14 Jun 2026) — 6G deployment scenarios and
  requirements, aligned to M.2160. First 6G RAN study. [R3]
- **Release 21 timeline** (approved 10 Jun 2026, TSGs#112): [R4]

  | Milestone | Date |
  |---|---|
  | 5G-Adv./6G package approval, Stage-1 freeze | **Mar 2027** |
  | Stage-2 freeze (80% checkpoint Mar 2028) | **Jun 2028** |
  | Stage-3 freeze / functional freeze | **Dec 2028** |
  | ASN.1 / OpenAPI freeze | **Mar 2029** |

- 6G radio studies at WG level: **TR 38.960 (FS_6G_Radio)**, split across RAN1–4
  (PHY, protocols, architecture, RF). [R3]
- Agreed terminology: **6GR / 6G RAT / 6G RAN / 6GC / 6GS**. [R3]
- **AI-RAN Alliance became a 3GPP Market Representation Partner (Oct 2026)** — AI-RAN
  is now inside the standards process, not beside it. [R5]

**Implication:** the air interface is still being defined. A neural PHY design that
is *parameterised and re-trainable* is more valuable now than a hard-wired one.

---

## 2. The six scenarios and the numbers that drive hardware

| Scenario | What it stresses | Hardware consequence |
|---|---|---|
| **IC** — immersive communication | 50–200 Gbps peak, 300–500 Mbps experienced | wide bandwidth, high-order MIMO, huge LDPC throughput |
| **HRLLC** — hyper-reliable low latency | 0.1–1 ms, 10⁻⁵–10⁻⁷ error | deterministic pipeline, no off-chip round trips |
| **MC** — massive communication | 10⁶–10⁸ devices/km² | cheap, low-power PHY; scheduling in hardware |
| **UC** — ubiquitous connectivity | cell-edge, satellite/NTN | robust coding, low-SNR neural receivers |
| **AIAC** — AI and communication | distributed learning + inference *in* the link | datapath must run NN layers inline |
| **ISAC** — integrated sensing & comm | detection, localization, imaging, mapping | shared front-end; radar-like processing |

Other IMT-2030 capability targets: **1–10 cm positioning**, **1.5–3× spectral
efficiency**, **30–50 Mbps/m² area traffic**, **500–1000 km/h mobility**,
sustainability and security/resilience as first-class design principles. [R2]

Map these to a single design point and you get the chip's spec:

> *A receiver-side, AI-native PHY tile for wideband massive-MIMO OFDM, that keeps
> the entire per-slot chain — channel estimation, MIMO detection, soft demapping —
> on-chip, with the neural network inline and re-configurable.*

---

## 3. The five technology pillars, and how they connect

```
                 ┌───────────────────────────────────────────────┐
                 │            6G SYSTEM (IMT-2030)               │
                 │  IC · HRLLC · MC · UC · AIAC · ISAC           │
                 └───────────────┬───────────────────────────────┘
                                 │
        ┌────────────────────────┼────────────────────────────┐
        │                        │                            │
   AI-NATIVE AIR           AI-RAN / dApps              DIGITAL TWIN
   INTERFACE               (O-RAN, E3, inline)         (AODT, Sionna)
        │                        │                            │
  neural TX/RX,              scheduling,                 ray-traced
  learned precoder,          slice control,              channels,
  semantic coding            sensing apps                training data
        │                        │                            │
        └────────────┬───────────┴──────────────┬─────────────┘
                     │                          │
             ┌───────▼────────┐        ┌────────▼─────────┐
             │  BASEBAND HW   │        │  SPECTRUM / RF   │
             │  GEMM, FFT,    │        │  FR3 (7–15 GHz), │
             │  LDPC, LUTs    │        │  mmWave, THz     │
             └────────────────┘        └──────────────────┘
```

### 3.1 AI-native air interface
The receiver is the highest-leverage target: it replaces a hand-built chain
(pilot LS → interpolation → MMSE → demapper) with one learned function from
received grid + pilot mask to LLRs. NVIDIA's **Sionna** made this reproducible
(differentiable link-level simulation, GPU ray tracing), and the 2026 literature
has moved from "does it work" to "how do we make it cheap, robust and
hardware-real." [R6][R7]

### 3.2 AI-RAN and inline dApps
The dApp paper [R8] is the most important systems result for us: an inline PHY
function (a neural receiver) **cannot** live outside the DU process — an external
indication/response interface has no return path inside the same slot, and under
load only **in-process** paths hold a **100 µs** control deadline. Translation:
the accelerator must sit on the same die/package as the PHY scheduler, or at least
on a cache-coherent, interrupt-free path.

### 3.3 ISAC
Sensing shares the waveform and the front-end. A receiver tile that already has
the time–frequency grid and a fast FFT can reuse them for range/Doppler and
angle estimation. This is why ISAC belongs in the *same* accelerator, not a
separate radar chip. [R9]

### 3.4 Spectrum
FR3 (7–15 GHz) is the pragmatic 6G band: better propagation than mmWave,
more bandwidth than sub-6. It keeps ADC/DAC, PA and antenna arrays buildable for a
student/lab project. THz (>100 GHz) is real ([R10], ITU-R M.2541) but is an RF
problem before it is a baseband problem.

### 3.5 Digital twins
AODT + Sionna RT generate site-specific channels that (a) train the neural
receiver and (b) act as a verification oracle. The 2026 result [R11] shows a
site-trained neural receiver reaching **16.2 Mb/s vs 4.1 Mb/s** conventional at an
NLOS corner — a 4× uplink gain from *twin-trained* inference. Our simulator should
therefore have a "twin mode": train on ray-traced channels, evaluate on 3GPP CDL.

---

## 4. What the 2026 literature actually says (and the silicon lesson)

| Work | Key number | Silicon lesson |
|---|---|---|
| **SWAN-Rx** — windowed axial-attention neural receiver [R12] | 16.9% / 39.7% fewer params than NRX / DeepRx-MIMO; 56% / 36% fewer FLOPs; **compute grows linearly with bandwidth** | attention over a *bounded* window is the scalable primitive → fixed-size attention tile, not full-grid attention |
| **4-bit MU-MIMO neural receiver** [R13] | 8-bit within **0.05 dB** of FP32; **FP4 (E2M1)** loses 1.3–1.4 dB, INT4 loses 3.3–3.7 dB; 66× fewer bit-ops, 8.8× less weight storage | use **FP8 E4M3** as the safe default (E2M1 optional); INT4 is the wrong format for this data |
| **Spatio-temporal MIMO autoencoder** [R14] | 2.2 dB gain at 4×4; **4.6× energy efficiency** on edge accelerator | decouple spatial/temporal processing → two smaller engines instead of one huge tensor unit |
| **KAN vs MLP receiver** [R15] | 61.5% fewer parameters at comparable BER | non-linear units with LUTs can beat dense GEMM on area |
| **PARGAR** — graph-attention receiver [R16] | better BER under sparse pilots | pilot-aware sparse connectivity → sparsity-aware datapath |
| **Skip-RNN** — structured recurrent receiver [R17] | works at extremely low pilot overhead | small state (IIR/FIR) fits on-chip SRAM; no backprop at runtime |
| **Adversarial robustness** [R18] | gradient masking in unrolled LDPC; BLER ×10–10⁴ under attack | security testing must be in the verification plan, not an afterthought |
| **Site-specific twin receiver on DGX Spark** [R11] | 16.2 vs 4.1 Mb/s NLOS | twin-trained weights are a product feature |
| **Real-time dApps** [R8] | inline PHY needs <100 µs, only in-process meets it under load | **on-package / inline accelerator**, not a PCIe add-in card |
| **SIP-OFDM neural transceiver** [R19] | lower BER/goodput in high mobility | joint TX/RX learning → programmable waveform, not fixed OFDM only |

The convergent picture: **attention/conv over a bounded RE window, FP8, linear
compute in bandwidth, tiny on-chip state, inline latency.** That is a *specific*
chip, and it is buildable.

---

## 5. From theory to a chip: the four-layer stack we will build

```
L4  Application / demo        BER, throughput, latency, power vs baseline
L3  Architecture              AERA-1 block diagram, memory, interfaces
L2  Bit-true model            fixed-point / FP8 emulation, golden vectors
L1  RTL                       SystemVerilog, Verilator, yosys, sky130/FPGA
L0  Theory                    OFDM, MMSE, neural receiver, 3GPP channels
```

Each layer is verifiable against the one below it. That is how "a theoretical
concept" becomes "a real chip" without hand-waving: every number in the
architecture doc is reproduced by a model, and every model output is reproduced
by RTL.

See `chip/ARCHITECTURE.md` for the concrete design and `chip/ROADMAP.md` for the
Dec 2026 plan.

---

## 6. Honest scope

A commercial 6G baseband SoC is ~5–10 years and tens of millions of dollars
(5 nm, hundreds of engineers, RF co-design). What is achievable **by 31 Dec 2026**
with this workspace is:

1. a defensible **architecture spec** for an AI-native PHY tile,
2. a **bit-true model** with published BER/FLOPs/latency numbers,
3. **RTL for the core compute tile** that simulates and synthesises,
4. an **area/timing/power estimate** on sky130 or an FPGA, and
5. optionally a **shuttle submission** (TinyTapeout-class) for a proof block.

That is a real chip-design result — the same artefacts a tapeout starts from — and
it is honest about what is not: no fabricated 6G SoC in three weeks.

---

## References

- [R1] ITU-R M.2160, IMT-2030 Framework — https://www.itu.int/rec/R-REC-M.2160/en
- [R2] ITU-R WP 5D IMT-2030 page (M.2576/2577/2578, timeline, scenarios, KPIs) — https://www.itu.int/en/ITU-R/study-groups/rsg5/rwp5d/imt-2030/Pages/default.aspx
- [R3] 3GPP, "First 6G RAN study approved" (TR 38.914, TR 38.960, terminology) — https://www.3gpp.org/news-events/3gpp-news/6g-38914
- [R4] 3GPP, "Timeline for Release 21" — https://www.3gpp.org/news-events/3gpp-news/rel21-timeline
- [R5] 3GPP partner news, AI-RAN Alliance joins as MRP — https://www.3gpp.org/news-events/partner-news/ai-ran-mrp
- [R6] NVIDIA AI Aerial (Sionna, ACAR, Aerial Framework, AODT, ISAC) — https://developer.nvidia.com/industries/telecommunications/ai-aerial
- [R7] Sionna — https://github.com/NVlabs/sionna
- [R8] O'Shea et al., "Real-Time dApps for AI-RAN: Measured Interface Requirements for Inline PHY and Slot-Level Control," arXiv:2609.07805
- [R9] NVIDIA Aerial ISAC SDK — https://github.com/NVIDIA/aerial-isac-sdk
- [R10] ITU-R Report M.2541, IMT above 100 GHz — https://www.itu.int/pub/R-REP-M.2541
- [R11] Chen et al., "Digital Twin-Driven Site-Specific Neural Receiver for 5G NR on NVIDIA DGX Spark," arXiv:2611.13490
- [R12] Kou & Shen, "SWAN-Rx: Efficient and Bandwidth-Scalable Neural Reception for MIMO-OFDM," arXiv:2611.20058
- [R13] Yellapragada et al., "Floating-Point Microformat Quantization and Pruning for Efficient MU-MIMO Neural Receivers," arXiv:2609.31177
- [R14] Martinez Alonso et al., "Energy Efficient End-to-End MIMO Wireless Autoencoder based on Spatio-Temporal Projection," arXiv:2611.36223
- [R15] Ertan et al., "Common-Loss Parameter-Efficiency Analysis of MLP and KAN Neural Receivers," arXiv:2609.25847
- [R16] Norouzi et al., "PARGAR: Pilot-Aware Graph Attention for Sparse-Pilot Neural OFDM Receivers," arXiv:2611.06432
- [R17] Khan et al., "Telling Neural Network What We Know: Weight Configuration for RNN … NextG Real-Time Neural Receiver," arXiv:2610.31210
- [R18] Saini et al., "On the Adversarial Vulnerability of Neural Receivers with Unrolled LDPC Decoders," arXiv:2610.30345
- [R19] Wang et al., "End-to-End SIP-OFDM Neural Transceiver with Dual-Axis Time-Frequency Token Mixing," arXiv:2612.01297
