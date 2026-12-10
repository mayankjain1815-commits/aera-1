# Program plan — 7 Dec → 31 Dec 2026

Owner: Mayank Jain · Status date: **7 Dec 2026** · Companion docs:
`docs/team.md` (roles/rules), `docs/ngc-org-admin.md` (org console),
`chip/ROADMAP.md` (engineering gates), `STATUS.md` (onboarding checklist).

---

## North star

Ship a **defensible front-half-of-tapeout** for an AI-native 6G PHY receive tile:
a trained model, a bit-true FP8 reference, bit-exact RTL, synthesis numbers, and
a paper — every number reproducible from one command. Program access (NGC
entitlement) is already active, so it is no longer on the critical path.

## Where we are today

| Track | State |
|---|---|
| Program | NVIDIA AI Aerial **Active** (Evaluation, term 2031-12-04). Local repos cloned, venv ready. |
| NGC org | Console accessible; profile/teams/service keys still to be configured. |
| Chip | Gates **G1–G4 met**: model beats LS+MMSE, FP8 penalty measured, INT8/FP8 RTL bit-exact, real-weight co-sim clean. |
| Chip gaps | Fmax/power (sky130 area is measured: 0.621 mm²). |
| Team | 1 person (you). Roles defined in `docs/team.md`; first hire = RTL/verification. |

---

## Four weeks

| Week | Dates | Outcome (must be demonstrable) |
|---|---|---|
| **0 — setup** | 7–9 Dec | NGC org + teams + access policy configured; git repo + CI skeleton; team decision made; backlog owned. |
| **1 — model evidence** | 8–14 Dec | 64-QAM + 256-QAM numbers; coded-BLER (LDPC-lite) result; checkpoint provenance manifest. |
| **2 — RTL** | 15–21 Dec | Windowed-attention tile bit-exact vs golden vectors; softmax LUT; lint clean; co-sim extended. |
| **3 — closure** | 22–28 Dec | sky130 (or FPGA) area/Fmax/power; measured numbers replace projections in `ARCHITECTURE`/`RESULTS`/`PAPER`. |
| **4 — write-up** | 29–31 Dec | `RESULTS.md` final table; `PAPER.md` 5–8 pages; `scripts/reproduce.sh` clean run from scratch. |

**Cut list if something slips:** 256-QAM → coded BLER → attention tile.
Never cut the INT8/FP8 GEMM + softmax tile, reproduction, or the honest
measured-vs-projected labelling.

---

## Backlog

Priority: **P0 = this month**, **P1 = this month if capacity**, **P2 = next**.
`[you]` = needs your account/decision; `[me]` = I can do it on this Mac;
`[gpu]` = needs the GPU host.

### A. Program & infrastructure

| ID | Item | Pri | Who | Est | Status |
|---|---|---|---|---|---|
| A1 | Confirm org name + active org (`mayank-6g-dev`) | P0 | you | 5 min | ☐ |
| A2 | Org profile: name, description, contact | P0 | you | 10 min | ☐ |
| A3 | Create teams `aera-core`, `aera-read` | P0 | you | 10 min | ☐ |
| A4 | Activity-log baseline + weekly review | P0 | you | 5 min | ☐ |
| A5 | Decide GPU target (NGC vs AWS) | P0 | you | 10 min | ☐ |
| A6 | Register/read Aerial Forum | P1 | you | 15 min | ☐ |
| A7 | `ngc` CLI + service key on GPU host | P1 | gpu | 30 min | ☐ |
| A8 | Provision GPU host; verify `nvidia-smi`, Docker, `nvcc` | P1 | gpu | 1 h | ☐ |
| A9 | Pull Aerial container, run one sample | P2 | gpu | 2 h | ☐ |
| A10 | AODT worker smoke test | P2 | gpu | half day | ☐ |

### B. Chip — AERA-1

| ID | Item | Pri | Who | Est | Gate |
|---|---|---|---|---|---|
| B1 | `git init` + first commit + `.gitignore` hardening | P0 | me ✅ | done | — |
| B2 | 64-QAM and 256-QAM generality (`qam.py`) | P0 | me ✅ | done | G2 |
| B3 | Coded-BER check (rate-1/2 K=7, soft Viterbi) | P0 | me ✅ | done | G2b |
| B3b | Cross-slot interleaved coded BER (4 slots, ± fade diversity) | P1 | me ✅ | done | G2b |
| B4 | Checkpoint provenance manifest (SHA-256 + config) | P0 | me ✅ | done | G3 |
| B4b | Pilot-corruption / security sweep (`perturb.py`) | P1 | me ✅ | done | security |
| B5 | Windowed-attention RTL + bit-exact co-sim | P0 | me ✅ | done | G4b |
| B6 | Exp + reciprocal LUTs (`exp_lut.svh`, `inv_lut.svh`) | P0 | me ✅ | done | G4b |
| B6b | Serialized attention tile + synthesis (15,068 cells) | P0 | me ✅ | done | G4b |
| B6c | Lane-parallel attention tile (8 lanes, 64 MACs, 22 cycles/window) | P0 | me ✅ | done | G5 |
| B6d | Widen to a 1,024-MAC array (d=32, 4 heads; 2.02 GHz target) | P1 | me | 3 d | G5 |
| B6e | Time-share attention LUTs — measured 97,209 cells at 40 cycles; loses on area×time | P2 | me ✅ | done | G5 |
| B7 | Verilator lint clean + CI fast tests | P1 | me ✅ | done | — |
| B8 | sky130 OpenLane run (Docker/cloud) | P0 | gpu | 1 d + queue | G5 |
| B9 | FPGA Fmax via nextpnr (if board/tool available) | P1 | gpu | 1 d | G5 |
| B10 | Update RESULTS/PAPER with measured area/Fmax/power | P0 | me+you | half day | G6 |
| B11 | TinyTapeout-class tiny tile submission | P2 | you | 1 wk | optional |

### C. Team & process

| ID | Item | Pri | Who | Est | Status |
|---|---|---|---|---|---|
| C1 | Decide team size and roles (`docs/team.md`) | P0 | you | 10 min | ☐ |
| C2 | Invite first member (RTL/verification) | P0 | you | 10 min | ☐ |
| C3 | `CODEOWNERS` + PR template | P0 | me ✅ | done | ✅ |
| C4 | Adopt Mon/Wed/Fri cadence | P1 | all | ongoing | ☐ |
| C5 | First Friday demo with one number | P1 | all | 30 min | ☐ |

---

## Next 48 hours

1. **[you, 25 min]** NGC: confirm org, fill profile, create `aera-core` /
   `aera-read`, note the activity-log baseline. Follow
   `docs/ngc-org-admin.md` §"Set it up once".
2. **[you, 10 min]** Decide NGC vs AWS for the GPU host, and whether to invite
   a first teammate now.
3. **[me, same day]** Run 64-QAM + 256-QAM, add the checkpoint manifest, and
   start the attention tile. No dependency on NGC or the GPU.

## Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Attention tile overruns | Medium | Timebox 4 days; ship GEMM+softmax tile and cut attention. |
| No Docker/PDK on this Mac | High | Run OpenLane on the cloud GPU host or GitHub Actions; generic Yosys numbers stay labelled. |
| Team stays at 1 person | Medium | Roles become sequential; recruit RTL/verification first. |
| GPU host never provisioned | Medium | Chip track is GPU-independent; Aerial track waits, and that is stated. |
| Numbers drift from docs | Low | `reproduce.sh` is the gate; CI runs the fast subset. |

## Needs you vs needs nobody

**Needs you:** NGC org/profile/teams, GPU choice + provisioning, Aerial Forum
sign-in, teammate invitations, final review of the paper.

**Needs nobody:** model experiments, QAM/coded-BLER, RTL, co-sim, synthesis
(generic), docs, repo/CI. I can keep that moving today.
