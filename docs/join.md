# Join AERA-1 — an open, evidence-first 6G PHY tile

**Status: recruiting 2–3 volunteer collaborators (RTL/verification first), open
only to people selected for the NVIDIA 6G Developer Program. Remote, async,
5–8 h/week for 12 weeks. No salary — this is a knowledge-sharing collaboration.**

AERA-1 is an independent, student-led project building an **AI-native 6G PHY
receive tile**: a learned channel estimator and windowed-attention receiver taken
from a PyTorch model to **bit-exact RTL**, then to measured silicon area. It is
not a slide deck. The repo already contains:

- a link-level OFDM model whose learned estimator beats LS+MMSE by **+0.73 to
  +1.87 dB** (150 independent channel realisations, ±s.e.), with negative
  results kept;
- **bit-exact RTL** for the INT8 MAC array, FP8 multiplier, requantiser and
  three attention tiles — **1.28 M outputs, 0 mismatches**, checked by Verilator
  co-simulation against the Python reference;
- a lane-parallel attention tile at **22 cycles/window** and measured **sky130
  HD area** (0.686 mm², fast-mapped upper bound) from a one-command flow;
- CI that reruns the fast evidence suite on every push.

No NDAs, no "idea people", no 10-person roster. Three owners, one artefact per
week, every number reproducible by a command.

> Independent project. Uses NVIDIA Aerial / NGC and open PDKs; it is **not** an
> NVIDIA product or an NVIDIA employment offer.

## Eligibility

You must have been **selected for the NVIDIA 6G Developer Program**. This
recruiting round is only for that cohort, so we start from a shared baseline of
tools, access and intent. Say so in your application; a screenshot or the
selection email is enough. Do not send account IDs, keys or any credential.

If you were not selected, the repo and all results stay public — you are welcome
to learn from it, but this team round is closed.

## Who we need (in priority order)

### 1. RTL & verification — *critical path*
Own `chip/rtl/`, testbenches and lint. You will widen the attention tile to the
d=32 / 4-head point, add assertions and coverage, and keep the bit-exact
contract green.
**You need:** SystemVerilog you have actually simulated, comfort with Verilator
or Icarus, and the habit of proving a module against a reference — not just
"it lints".
**First task (~4 h):** take one backlog item, add a failing test first, then the
fix, and show `make -C chip/rtl sim-...` passing in a PR.

### 2. Physical design & infrastructure
Own `chip/synth/`, `scripts/`, CI and the cloud GPU host. You will replace our
projected Fmax/power with OpenLane/OpenSTA numbers in Docker, keep
`scripts/reproduce.sh` honest, and make the GPU host reproducible.
**You need:** one real synthesis/PnR run you can explain (OpenLane, OpenROAD,
Vivado or Quartus), plus basic Linux/Docker.
**First task (~4 h):** containerise the synthesis flow and report one measured
number the repo does not have yet.

### 3. ML / PHY research (part-time, optional)
Own `research/` and model experiments: better baselines, Doppler/CFO robustness,
an LDPC stand-in, and honest ablations. PyTorch + DSP fundamentals.
**First task (~4 h):** reproduce one existing table from `chip/RESULTS.md` and
add one clearly-labelled negative or positive result.

### 4. Docs & reproducibility (shareable, ~3 h/week)
Turn measurements into a paper-quality narrative and figures. Every claim must
link to a command. Good entry point if you want a visible writing credit.

## How we work

- **Async first.** One written stand-up (3 lines) per working day in
  `notes/log/`; one 30-min Friday demo with **one number and one artefact**.
- **PRs, not pushes.** `main` is always green; one review; 24 h weekday SLA.
- **Measured vs projected is labelled.** Negative results are reported, not
  buried. Secrets never enter git.
- **12-week initial commitment**, then we decide together. You own one area and
  one backlog item at a time.

## Terms — read this before applying

- **Volunteer, unpaid.** No salary, stipend, equity or "we'll pay when funded".
  Do not apply if you need income from this. The 4-hour trial task is also
  unpaid.
- **What it is:** a knowledge-sharing collaboration. You learn by shipping real
  RTL/model work, you teach what you know in reviews and notes, and we all get
  a public artefact and a paper credit.
- **What it is not:** a course, a bootcamp, a certificate mill, or a title. We
  do not hand out "team lead" roles for showing up. Everyone owns work and
  reviews other people's work.

## What you get

- Named **co-authorship** on the write-up for a substantive contribution.
- A public, verifiable artefact (commits, RTL, measured numbers) you can show
  in interviews.
- A reference letter from the lead for work that ships.
- Direct feedback on your RTL/model/PD work from someone who has shipped the
  rest of the tile — knowledge shared both ways.

## How to apply — email

Send an email to **mayankjain1815@gmail.com** with subject
**`AERA-1 — <role>`** and **four lines** (no CV needed):

1. Role you want (1–4 above).
2. One thing you built and the command/link that proves it.
3. Hours per week and timezone.
4. The date you can start.
5. Confirmation that you were selected for the NVIDIA 6G Developer Program
   (screenshot or selection email; no IDs or keys).

Shortlisted applicants get the **unpaid 4-hour scoped task** matching the role.
We review the PR together; both sides can walk away after it. Then a two-week
mutual trial.

**Timeline:** applications close **7 days** after the post; first decisions
within **10 days**; start within **2 weeks**.

Contact: **mayankjain1815@gmail.com** · GitHub
`mayankjain1815-commits/aera-1`
