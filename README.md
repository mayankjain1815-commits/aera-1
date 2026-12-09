# NVIDIA 6G Developer Program — Project Workspace

**Member:** Mayank Jain — `1ds25ee073@dsce.edu.in`
**Approved:** 6 Dec 2026
**Program page:** https://developer.nvidia.com/6g-program

This folder holds everything for the NVIDIA AI Aerial / 6G work: cloned SDKs, a
Python environment for the Aerial Omniverse Digital Twin (AODT) client, and the
runbooks for the parts that need an NVIDIA GPU host or your NGC account.

---

## What is already done on this Mac (Apple Silicon, macOS 27.2.1)

| Item | Status |
|------|--------|
| GitHub `gh` CLI authenticated as `mayankjain1815-commits` | ✅ |
| Git LFS installed (needed by 3 of the repos) | ✅ `git-lfs 3.8.1` |
| 5 Aerial repos cloned, LFS assets pulled, working trees clean | ✅ `repos/` |
| Python venv with `aodt_client 1.6.0` (macOS REMOTE mode) | ✅ `.venv/` |
| NGC account + entitlement | ✅ **Active** — NVIDIA AI Aerial, Evaluation, term 2031-12-04 |
| GPU/Linux host for RAN + AODT worker + digital twin | ⏳ needs hardware/cloud |

Nothing here runs CUDA on macOS — Apple Silicon has no NVIDIA GPU. The AODT
**client** works locally; the **worker**, the **RAN SDK**, and the **digital twin
solver** run on a Linux machine with an NVIDIA GPU (or an NGC/AWS GPU instance).
See `docs/gpu-host.md`.

---

## Directory map

```
nvidia-6g/
├── README.md                  # this file
├── STATUS.md                  # checklist against NVIDIA's 5 onboarding steps
├── PLAN.md                    # 7–31 Dec plan, backlog, next 48 hours
├── .github/                   # PR template, CODEOWNERS, fast-check CI
├── .venv/                     # Python 3.13 env: aodt_client, torch, numpy
├── requirements.txt           # pinned Python deps for the chip work
├── docs/
│   ├── ngc-onboarding.md      # NGC account, org, CLI, invite acceptance
│   ├── ngc-org-admin.md       # org console: profile, teams, users, keys, logs
│   ├── team.md                # roles, ownership, operating rules, cadence
│   ├── gpu-host.md            # Ubuntu + driver + CUDA + Docker + DOCA setup
│   ├── cloud-gpu.md           # provisioning an NGC / AWS GPU instance
│   └── aerial-repos.md        # what each repo is and how they fit together
├── research/
│   └── 6G-deep-dive.md        # standards + 2026 literature → silicon implications
├── chip/                      # AERA-1: the AI-native PHY accelerator
│   ├── ARCHITECTURE.md        # design contract, block diagram, budgets
│   ├── ROADMAP.md             # 6–31 Dec plan, gates, definition of done
│   ├── RESULTS.md             # every measured number, proven vs projected
│   ├── PAPER.md               # arXiv-style write-up
│   ├── model/                 # PyTorch link-level model, receiver, budget.py
│   ├── bittrue/               # E4M3 FP8 emulation, FP8 eval, RTL co-sim
│   ├── rtl/                   # SystemVerilog MAC array, FP8 mul, requant, attention, testbenches
│   └── synth/                 # Yosys generic cells + sky130 area (synth.sh, sky130.sh)
├── repos/
│   ├── aerial-cuda-accelerated-ran/   # cuPHY, cuMAC, pyAerial  (SDK 26-2-cubb)
│   ├── aerial-framework/              # Python→GPU pipeline toolchain (0.1.0)
│   ├── aerial-omniverse-digital-twin/ # AODT client + deploy stack
│   ├── aerial-isac-sdk/               # ISAC SDK (v1.1.0)
│   └── aerial-sample-apps/            # asim-ran, asim-mc, dApps, O-RAN samples
├── notes/                     # scratch notes, experiments
└── scripts/
    ├── check-env.sh           # report what is installed / missing
    ├── sync-repos.sh          # pull latest + LFS for all repos
    ├── fast-check.sh          # selftests + RTL lint/sims (pre-commit, CI)
    └── reproduce.sh           # regenerate every number in chip/RESULTS.md
```

---

## The 6G work: research → architecture → silicon

Two tracks run here. The **program track** is the NVIDIA onboarding above. The
**engineering track** is building an actual 6G baseband accelerator.

1. **`research/6G-deep-dive.md`** — what IMT-2030 actually requires, where 3GPP
   Release 21 sits, and what the 2026 literature says. Ends with the one
   conclusion that matters for hardware: the per-slot receive chain must run the
   neural network **inline**, at FP8, with compute that grows linearly with
   bandwidth.
2. **`chip/ARCHITECTURE.md`** — **AERA-1**, an AI-native PHY tile:
   antenna compression → OFDM → inline neural receiver → soft demapper.
3. **`chip/ROADMAP.md`** — the honest path from theory to a defensible chip
   result by 31 Dec 2026.
4. **`chip/RESULTS.md`** — every measured number, split into *proven* and
   *projected*. **`chip/PAPER.md`** — the write-up.

```bash
# the whole pipeline, one command
./scripts/reproduce.sh

# or by stage
./.venv/bin/python chip/model/nr_neural_rx.py eval --snrs 0 5 10 15 20
./.venv/bin/python chip/bittrue/eval_fp8.py
make -C chip/rtl sim && make -C chip/rtl sim-requant
./chip/synth/synth.sh
```

### Headline numbers (measured, 6 Dec 2026)

| What | Result |
|---|---|
| Learned channel estimator vs LS+MMSE | **+0.7 to +1.9 dB** (up to 21 % lower BER) |
| Modulation generality (same checkpoint) | 16-QAM **+0.6–1.1 dB**, 64-QAM **+0.4–0.8 dB**, 256-QAM **reverses** at 25–30 dB |
| Coded BER (rate-1/2 K=7, soft Viterbi) | gain survives FEC: **+10 % → +30 %** (1 slot); **+34 % → +48 %** with 4-slot interleaving |
| Pilot corruption (security gate) | learned estimator degrades **less** than LS: +15–38 % under pilot noise/nulling |
| FP8 E4M3 weights + activations | **+1.8 % BER** — inside the 0.2 dB budget |
| MAC array RTL | 4.1M MACs, **0 mismatches** vs int32 reference |
| Requant RTL | 200k values, **0 mismatches** (found+fixed a real overflow) |
| Windowed-attention RTL | parallel reference **0 mismatches** (1.28M outputs); serialized tile **15,068 cells** (correctness vehicle); lane-parallel tile bit-exact at **22 cycles/window**, 2× short of the 91.7 M windows/s target |
| Checkpoint provenance | SHA-256 manifest (`neurorx.manifest.json`), drift-checked in CI |
| Compute at 273 PRB / 8 streams | 57,664 MAC/RE → 42.3 TMAC/s ≈ **85 TOPS** |
| Synthesis (Yosys, generic) | **67,416 + 15,068 + 106,660 cells**, 4,097 + 2,020 + 4,704 flops, 0 problems |
| sky130 HD area | **0.621 mm²** measured for MAC+serialized tile (27.9 % sequential); **0.686 mm²** lane-parallel tile (fast map) |

Full detail, including what is *projected* rather than measured, is in
**`chip/RESULTS.md`**.

> What this is and is not: it is a real architecture, a trained model, an
> FP8-emulated bit-true reference, RTL that simulates bit-exactly, and a
> synthesised netlist. It is **not** a fabricated 6G SoC — that is years and
> millions of dollars. See `chip/ROADMAP.md` §"definition of done".

---

## Quick start

```bash
cd ~/nvidia-6g

# 1. See what this machine has and what's still missing
./scripts/check-env.sh

# 2. Confirm the AODT client imports and shows its CLI
./.venv/bin/python -c "import aodt_client; print(aodt_client.DigitalTwinClient)"

# 3. Fast checks (model invariants, bit-true refs, RTL lint + sims)
./scripts/fast-check.sh

# 4. Full evidence run (BER sweeps, synthesis) — ~minutes
./scripts/reproduce.sh

# 5. Real sky130 area only (fetches a 12 MB liberty on first run)
./chip/synth/sky130.sh

# 6. Read the onboarding checklist
cat STATUS.md
```

---

## What each repo gives you

- **`aerial-cuda-accelerated-ran`** — the 5G/6G gNB L1/L2 SDK: `cuPHY` (physical
  layer), `cuMAC` (scheduler), `pyAerial` (Python AI/ML hooks), `5GModel`
  (MATLAB waveform generation), plus a pre-built container flow.
  Start: `repos/aerial-cuda-accelerated-ran/README.md`
- **`aerial-framework`** — turn Python/JAX/PyTorch into microsecond-latency GPU
  pipelines, with a DOCA/DPDK runtime. Development needs any NVIDIA GPU with
  compute capability ≥ 8; real-time testing needs a NIC + isolated CPU cores.
  Docs: https://docs.nvidia.com/aerial/framework/latest/index.html
- **`aerial-omniverse-digital-twin`** — physics-based ray-traced radio
  propagation. Client (macOS ✅, REMOTE mode) talks gRPC to a worker stack that
  you bring up with `deploy/build.sh` + `deploy/up.sh` on a GPU Linux box.
- **`aerial-isac-sdk`** — integrated sensing and communication examples/dApps.
- **`aerial-sample-apps`** — reference gNB apps (`asim-ran`, `asim-mc`), dApps,
  and `ocudu-aerial`.

---

## Recurring tasks

```bash
./scripts/sync-repos.sh      # fast-forward all repos and re-pull LFS
./scripts/check-env.sh       # health check after installing new tools
```

## Key links

- AI Aerial docs hub — https://docs.nvidia.com/aerial/index.html
- Aerial Forum (program updates) — linked from the 6G program page
- NGC catalog (Aerial container) — https://catalog.ngc.nvidia.com/orgs/nvidia/teams/aerial/containers/aerial-cuda-accelerated-ran
- AODT client on PyPI — https://pypi.org/project/aodt-client/

> Note: Aerial repos say NVIDIA is **not accepting external contributions** at
> this time. Use them for building/testing; keep your own work in `~/nvidia-6g`
> (this folder) rather than as PRs to the SDK repos.
