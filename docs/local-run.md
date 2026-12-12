# Running AERA-1 on a friend's laptop

The **chip track needs zero NVIDIA software** — no CUDA, no NGC login, no Docker. It runs on any macOS or Linux laptop with Python, Verilator, Yosys, and make.

## One-time install on the friend's laptop

macOS:
```bash
brew install python3 verilator yosys git make
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Linux (Ubuntu/Debian):
```bash
sudo apt install python3 python3-pip verilator yosys make git
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run the full evidence suite

From a clean checkout of `https://github.com/mayankjain1815-commits/aera-1`:

```bash
./scripts/fast-check.sh        # model + checkpoint + all RTL bit-exact sims (~minutes)
```

That covers: model invariants, checkpoint SHA-256 provenance, exhaustive FP8 multiplier (all 65,536 pairs), requant, gemm, attention (parallel + serialized + lane-parallel + time-shared), and Verilator lint.

For the complete 15-stage reproduction (including QAM sweeps, coded BER, sky130 area):

```bash
./scripts/reproduce.sh
```

## What does NOT run on a friend's laptop

| Item | Why | Where it runs |
|------|-----|---------------|
| Full OpenLane synthesis (Fmax/power) | Needs Docker + 16 GB+ RAM; macOS can't run Linux containers natively | Cloud GPU host (NGC or AWS) |
| NVIDIA Aerial / CUDA workloads | Needs NVIDIA GPU + NGC account | Cloud GPU host |
| Measured Fmax/power numbers | Same as OpenLane | Cloud GPU host |

sky130 **area** is already measured locally: 0.686 mm² for the lane-parallel tile. Fmax/power remain projections until an OpenLane run on the GPU host.

## Data safety

Nothing leaves the laptop unless you `git push` to GitHub. The checkpoint (`chip/model/neurorx.pt`) and all results are in the public repo by design — no secrets in git.

## If the friend gets stuck

`./scripts/check-env.sh` prints exactly what's missing (Verilator, Yosys, Python venv, etc.). Paste that output in a GitHub issue or the PR.
