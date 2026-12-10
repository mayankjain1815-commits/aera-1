# Onboarding checklist

Tracking exactly what NVIDIA's approval email asks for.

Legend: ✅ done · ⏳ waiting on you/hardware · ⬜ not started

## 1. Member updates — Aerial Forum
- ⏳ Register/read the Aerial Forum (link is in the member email / 6G program page).
  No install needed; this is a browser sign-in you must do with your NVIDIA account.

## 2. Software download — NVIDIA AI Aerial GitHub
- ✅ Cloned `aerial-cuda-accelerated-ran` (SDK `26-2-cubb`)
- ✅ Cloned `aerial-framework` (`0.1.0`)
- ✅ Cloned `aerial-omniverse-digital-twin`
- ✅ Cloned `aerial-isac-sdk` (`v1.1.0`)
- ✅ Cloned `aerial-sample-apps`
- ✅ Git LFS installed and all LFS assets pulled (working trees clean)

## 3. NVIDIA Cloud Account (NGC)
- ✅ NGC access accepted: **NVIDIA AI Aerial** entitlement — Status **Active**,
  Type **Evaluation**, Term **2031-12-04**, Auto-renewal No.
- ✅ Org admin console reachable (`org.ngc.nvidia.com`).
- ⏳ Confirm the org name / make it the active org (suggested `mayank-6g-dev`).
- ⏳ Fill Organization Profile; create teams `aera-core` / `aera-read`;
  note the Activity Log baseline (`docs/ngc-org-admin.md`).
- ⏳ Install `ngc` CLI + service key **on the GPU host** (`docs/ngc-onboarding.md`).
- ⏳ Cloud GPU target still to confirm: NGC vs AWS (`docs/cloud-gpu.md`).

## 4. Documentation
- ⬜ Read the Aerial docs hub: https://docs.nvidia.com/aerial/index.html
- ⬜ Skim the AODT verify-installation guide.
- ⬜ Read `repos/aerial-cuda-accelerated-ran/README.md` and
  `repos/aerial-framework/README.md`.

## 5. GPU host (prerequisite for running anything)
- ⏳ Provision a **cloud GPU** (NGC or AWS) for RAN and the AODT worker — decided:
  cloud. See `docs/cloud-gpu.md` + `docs/gpu-host.md`.
- ⬜ Verify `nvidia-smi`, Docker + NVIDIA Container Toolkit, `nvcc`.

## Local (this Mac) — completed
- ✅ Git LFS
- ✅ `gh` authenticated (`mayankjain1815-commits`)
- ✅ `aodt_client 1.6.0` in `~/nvidia-6g/.venv` (REMOTE mode → needs a worker)
- ✅ Repo sync + env-check scripts

## 6. Chip track — AERA-1 (independent of NGC, runs locally)
- ✅ `research/6G-deep-dive.md` (ITU-R M.2576/2577/2578, 3GPP Rel-21, 2026 arXiv)
- ✅ `chip/ARCHITECTURE.md` (design point, block diagram, budgets)
- ✅ Link-level model: OFDM + Rayleigh/TDL + LS-MMSE baseline
- ✅ **Gate G1** — model reproduces theory (noiseless BER 0, perfect-CSI 1/(2γ) slope)
- ✅ **Gate G2** — learned channel estimator beats LS+MMSE by **+0.73 to +1.87 dB**
  (up to 21 % lower BER, 150 frames, ±s.e.); robust to 2× Doppler and denser
  pilots, smallest gain (+3 %) on much-slower channels where interpolation is
  already near-optimal
- ✅ **Gate G3** — FP8 (E4M3) weights *and* activations cost only **+1.8 % BER**,
  far inside the 0.2 dB budget; weights 56.5 KiB
- ✅ E4M3 bit-true emulation + self-test; `chip/bittrue/eval_fp8.py`
- ✅ RTL `gemm_array` 8×8×32 INT8, Verilator **bit-exact** (4.1M random MACs, 0 errors)
- ✅ **Gate G4** — RTL/co-sim on **real trained weights** (7.7M MACs, 3,780 GEMM
  cases, 0 mismatches); FP8 conv1 SNR 30.2 dB vs 20.6 dB for global-scale INT8
- ✅ **FP8 E4M3 multiplier RTL** — **all 65,536 input pairs bit-exact** vs the
  Python reference (exhaustive, incl. NaN/signed-zero/subnormals/ties); found and
  fixed a real rounding bug (dropped sticky bit, 660/65,536 one-ULP errors)
- ✅ RTL `requant` bit-exact (200k values); **found and fixed a real overflow bug**
- ✅ Yosys synthesis: **67,416 cells** (MAC array) + **15,068 cells** (serialized
  attention tile) + **106,660 cells** (lane-parallel tile) + **97,209 cells**
  (LUT-time-shared), 0 problems; lane-parallel runs **22 cycles/window**, 48×
  faster than serialized; time-sharing LUTs saves only 8.9 % for 40 cycles, so
  it loses on area×time (recorded as a negative result)
- ✅ 16-QAM generality: same QPSK-trained checkpoint holds **+0.6–1.1 dB**
  (max-log ML demapper), confirming it learned channel structure
- ✅ 64-QAM: **+0.4–0.8 dB** on the trained pilot pattern (same checkpoint)
- ⚠️ 256-QAM: **negative result** — +0.72 dB at 20 dB, then −0.88 / −5.94 dB at
  25/30 dB; denser pilots make high-order QAM worse. See `chip/RESULTS.md` §1.
- ✅ `chip/RESULTS.md` + `chip/PAPER.md` + `scripts/reproduce.sh` (15 stages,
  includes sky130 area)
- ✅ **Windowed-attention head RTL** — fully parallel reference bit-exact on
  20,016 windows / 1.28M outputs; **serialized tile** bit-exact on the same set,
  ≤1,066 cycles/window, **15,068 cells / 2,020 flops**; **lane-parallel tile**
  bit-exact on the same set at **22 cycles/window**, 64 shared multipliers
- ✅ **Coded BER after FEC** — estimator gain survives decoding and grows:
  +10.1 % BER at 0 dB → +30.0 % at 12 dB (rate-1/2 K=7, soft Viterbi);
  **+34→+48 %** with a 4-slot interleaver, BLER 0.85→0.72 at 10 dB
- ✅ **Pilot-corruption sweep** — under pilot noise and band nulling the learned
  estimator degrades *less* than LS+MMSE (+15–38 % BER advantage, 15/20 dB);
  random/structured attacks only, not worst-case (`chip/model/perturb.py`)
- ✅ **Checkpoint provenance** — SHA-256 manifest pins `neurorx.pt`; `--check`
  fails on drift (`chip/model/neurorx.manifest.json`)
- ⬜ sky130 Fmax/power (needs OpenLane — no Docker on this Mac)
- ✅ sky130 **area** measured: 0.500 mm² MAC array + 0.121 mm² serialized tile,
  and 0.686 mm² for the lane-parallel tile (fast ABC map, upper bound)
  (`chip/synth/sky130.sh`)

## 7. Team & process
- ✅ Roles, ownership and operating rules written (`docs/team.md`)
- ✅ NGC org console guide (`docs/ngc-org-admin.md`)
- ✅ 4-week plan + backlog (`PLAN.md`)
- ✅ PR template + `CODEOWNERS` (`.github/`)
- ⏳ Decide team size, invite first member (RTL / verification is the critical path)
- ⏳ Adopt Mon/Wed/Fri cadence (Mon plan, Wed blockers, Fri demo)

## Blocked on you
1. Confirm the NGC org name and make it the active org (`mayank-6g-dev` unless
   you chose otherwise), then fill the Organization Profile and create the
   `aera-core` / `aera-read` teams — 25 minutes, `docs/ngc-org-admin.md`.
2. Pick the cloud GPU target: **NGC** vs **AWS** (`docs/cloud-gpu.md`).
3. Decide whether to invite a first teammate now; if yes, the RTL /
   verification role unblocks the critical path.
4. For the Aerial track only: sign in to the Aerial Forum with your NVIDIA
   account.

## Not blocked (runs on this Mac)
- sky130 **area** (`chip/synth/sky130.sh`), lint, generic Yosys, Verilator
- Results/paper updates, repo + CI
- Cross-slot interleaved LDPC (bigger effort, optional before team is in)

## Blocked on a cloud/GPU machine
- sky130 **Fmax and power**: `sta` is not usable with this Yosys flow and no
  OpenSTA/OpenLane is installed here. One OpenLane run in Docker replaces both
  projections with measurements.

## Current plan
See `PLAN.md` for the 7–31 Dec timeline, prioritized backlog and the next 48
hours.
