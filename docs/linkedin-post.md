# LinkedIn / group post copy

Post the long version with the repo link in the first comment (LinkedIn
downranks posts with links in the body). Attach one image: the attention-tile
schedule or the sky130 area table from `chip/RESULTS.md`. Public role page:
`docs/join.md`.

---

## Long version (main post)

I am building **AERA-1**, an open AI-native 6G PHY receive tile — and I am
looking for 2–3 people to build it with me.

It is not a slide deck. The repo already has:

• a learned channel estimator that beats LS+MMSE by **+0.73 to +1.87 dB** in a
link-level OFDM model, negative results included;
• **bit-exact RTL** for the MAC array, FP8 multiplier and three attention tiles
— 1.28 M outputs, 0 mismatches against the PyTorch reference;
• a lane-parallel attention tile at **22 cycles/window** and **measured sky130
area** from a one-command flow;
• CI that reruns the evidence on every push.

The hardest part is not the idea. It is verification and physical design. So I
need:

**1. RTL / verification (priority)** — SystemVerilog, Verilator, bit-exact
co-sim, assertions. You will widen the attention datapath and keep it honest.
**2. Physical design / infra** — OpenLane/OpenSTA in Docker, CI, a reproducible
GPU host. Replace my projected Fmax/power with measured numbers.
**3. ML / PHY research (part-time)** — PyTorch + DSP, better baselines, Doppler
and coded-BER sweeps.

What it is: **5–8 h/week, remote, async, 12 weeks**, one owned area, Friday demo
with one number. Co-authorship and a public artefact you can show in interviews.
It is early-stage and credit-first; no salary is promised.

If you want in, DM me four lines: role, one thing you built + the command/link
that proves it, hours/week, and start date. I will reply within 24 h. Shortlisted
people get a scoped 4-hour task before either of us commits.

Independent project using NVIDIA Aerial/NGC and open PDKs — not an NVIDIA role.

#6G #RTL #SystemVerilog #ASIC #OpenSource #Wireless #DSP #PhysicalDesign

---

## Short version (reposts / groups)

Building **AERA-1**, an open AI-native 6G PHY receive tile: learned channel
estimation → bit-exact RTL → measured sky130 area. Model beats LS+MMSE by
+0.73–1.87 dB; 1.28 M RTL outputs, 0 mismatches; attention tile at 22
cycles/window.

Recruiting **RTL/verification** (priority), **PD/infra** (OpenLane/OpenSTA), and
part-time **ML/PHY**. 5–8 h/week, remote, 12 weeks, co-authorship + public
artefact. Credit-first, not salaried. DM me: role, one thing you built + proof,
hours/week, start date. Details in comments.

#6G #RTL #ASIC #OpenSource

---

## First comment (put the link here)

Role details, evidence and the application format:
<https://github.com/mayankjain1815-commits/nvidia-6g/blob/main/docs/join.md>

Happy to answer technical questions in the comments — especially "which number
would you not trust yet?" That is the conversation I want.

---

## Notes before posting

- Replace the GitHub URL with the real public repo URL; confirm `docs/join.md`
  is on `main` and the repo is public (or say "repo on request").
- Do **not** say "NVIDIA 6G team", "hiring", or "job" — it is an independent
  collaboration. The disclaimer line stays.
- Post Tuesday–Thursday morning in your timezone; reply to every comment within
  a few hours on day 1.
- If the response is overwhelming, switch the CTA to "comment AERA and I will
  send the task" — it keeps the thread alive and moves people to DMs.
