# AERA-1 — FAQ for recruiters, family, and anyone not deep in chips

Plain-English answers. If you can read this, you can ask follow-ups.

## What is AERA-1?

AERA-1 is an open, independent project building a **6G PHY receive tile** — the part of a wireless receiver that turns radio signals back into data. What makes it "AI-native" is that it uses a small learned (neural-network) channel estimator instead of the classical LS+MMSE math, then implements the whole thing in **bit-exact RTL** (register-transfer level, the actual hardware description) and measures its silicon area.

It is not a slide deck. The repo has a trained model, an FP8 bit-true reference, RTL that matches the Python model on 1.28 million outputs with zero mismatches, and measured sky130 area numbers.

## Is this an NVIDIA job?

No. It is an **independent, student-led project** that uses open PDKs (sky130) and NVIDIA Aerial/NGC cloud resources. It is not an NVIDIA product, not an NVIDIA employment offer, and not affiliated with NVIDIA as an employer.

## Is it paid?

No. This round is **volunteer, knowledge-sharing only** — no salary, no stipend, no equity. That is stated up front in every posting. The trade is co-authorship on any paper, a public artefact you can show in interviews, a reference letter, and line-by-line technical review.

## Who can join?

Only people who were **selected for the NVIDIA 6G Developer Program**. That's the one hard filter. You prove it with a screenshot or selection email — never account IDs, keys, or credentials.

## What roles are open?

1. **RTL / verification (priority)** — SystemVerilog, Verilator, proving hardware matches a Python reference bit-for-bit.
2. **Physical design / infrastructure** — OpenLane/OpenSTA in Docker, CI, turning projected speed/power numbers into measured ones.
3. **ML / PHY research (part-time)** — PyTorch + DSP, better baselines, Doppler and coded-BER sweeps.

Commitment is 5–8 hours/week, remote, async, for 12 weeks.

## How do I apply?

Email `mayankjain1815@gmail.com` with subject `AERA-1 — <role>` and four lines:
1. Role
2. One thing you built, plus the command or link that proves it
3. Hours per week
4. Start date
Plus one line confirming you were selected for the NVIDIA 6G Developer Program.

## What does "+1.87 dB" mean?

At 20 dB signal quality, the learned receiver needs **1.87 dB less signal** than the classical LS+MMSE estimator to reach the same error rate. In practical terms: at the top of the range it is about **21 % better in bit error rate**. Measured over 150 independent channel realizations with standard error smaller than the chart markers.

## What does "22 cycles per window" mean?

The attention tile processes one window of the signal every 22 clock cycles. The fully-serialized version takes up to 1,066 cycles for the same work — so the lane-parallel tile is about **48× faster**.

## What does "0.686 mm²" mean?

That's the measured area of the lane-parallel attention tile in the sky130 open PDK (a standard open-source chip process). Roughly a square 0.83 mm on a side — tiny, but real measured silicon area, not a projection.

## Are there negative results?

Yes, and they are kept, not hidden:
- **LUT time-sharing** saved 8.9 % area for 1.8× the cycles — area×time is 69 % worse, so it loses. Recorded as a loss.
- **256-QAM** degrades at high SNR (−5.94 dB at 30 dB); the same checkpoint that helps at QPSK/16-QAM/64-QAM hurts at 256-QAM. Recorded honestly.

## How do I know the numbers aren't made up?

Every headline number is reproducible with one command: `./scripts/reproduce.sh` runs 15 stages from model eval to RTL sim to sky130 area. CI reruns the fast subset on every push. The BER table on the recruiting card is plotted from `aera-1-ber.csv`, which is transcribed from `chip/RESULTS.md` — no image model touches the numbers.

## Can it run on a regular laptop?

Yes — the chip track (model, RTL simulation, sky130 area) needs only Python, Verilator, Yosys, and make. No NVIDIA GPU, no NVIDIA account, no Docker required. Full Fmax/power measurement needs OpenLane in Docker, which goes on a cloud GPU host.
