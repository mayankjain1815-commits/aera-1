# LinkedIn / group post copy

**Paste-ready plain text: `docs/linkedin-post.txt` (2,534 chars, under LinkedIn's
3,000 limit) and `docs/linkedin-comment.txt` for the first comment.** LinkedIn
does not render Markdown, so `**bold**` would appear as literal asterisks — the
`.txt` files are ASCII, no asterisks, no headings. The `.md` versions below are
the reference copy and keep emphasis for reading.

Post the long version with the repo link in the first comment (LinkedIn
downranks posts with links in the body). **Attach the poster**
`docs/assets/aera-1-recruiting.png` (2400×1254; the exact LinkedIn size is
`aera-1-recruiting-1200x627.png`). A denser datasheet variant is
`aera-1-recruiting-datasheet*.png`; the older 3D and flat cards are kept as
`-3d*` and `-flat*` alternates. Public role page: `docs/join.md`. Applications
go to **mayankjain1815@gmail.com**.

The card is print-style HTML/SVG — paper, ink, one accent — and every figure on
it is plotted from `aera-1-ber.csv`, which is transcribed from the measured
table in `chip/RESULTS.md`. No image model touches the numbers.

Render everything with one command (headless Chrome, 2x + 1x, no resampling):

```sh
./scripts/render-cards.sh
```

That writes `aera-1-recruiting.png` (2400×1254, the upload asset) and
`aera-1-recruiting-1200x627.png` from the poster template, plus the same pair
for the datasheet. Source of truth is `docs/assets/gen-cards.py`.

Two rules keep the text sharp, and breaking either one is what made the first
card look chipped when zoomed:

* **integer device scale only** — 1x and 2x, never a fractional factor and
  never a CSS `zoom`; Chrome rasterises glyphs at the zoomed size and letter
  fragments drop out;
* **no texture or noise overlay behind type** — the dotted-paper background
  speckled the letters once scaled. Plain paper reads cleaner.

Judge sharpness on the PNG at 100 %, not on the HTML in a browser pane.

**Eligibility: only people selected for the NVIDIA 6G Developer Program.** State
it in the post body, not only in the comments.

---

## Long version (main post)

I am building **AERA-1**, an open AI-native 6G PHY receive tile — and I am
looking for 2–3 people who want to **learn by building** and **share what they
know**.

This is a **volunteer, knowledge-sharing collaboration. There is no salary, no
stipend and no equity.** If you need a paid role, this is not it, and I would
rather say that upfront.

This round is open **only to people who were selected for the NVIDIA 6G
Developer Program**. That is the one hard filter: we start from the same tools
and the same intent.

What makes it worth your time is the work itself. The repo already has:

• a learned channel estimator that beats LS+MMSE by **+0.73 to +1.87 dB** in a
link-level OFDM model, negative results included;
• **bit-exact RTL** for the MAC array, FP8 multiplier and three attention tiles
— 1.28 M outputs, 0 mismatches against the PyTorch reference;
• a lane-parallel attention tile at **22 cycles/window** and measured sky130
area — **0.686 mm²**, 106,660 cells — from a one-command flow;
• CI that reruns the evidence on every push.

I need:

**1. RTL / verification (priority)** — SystemVerilog, Verilator, bit-exact
co-sim, assertions. You will widen the attention datapath and keep it honest.
**2. Physical design / infra** — OpenLane/OpenSTA in Docker, CI, a reproducible
GPU host. Turn projected Fmax/power into measured numbers.
**3. ML / PHY research (part-time)** — PyTorch + DSP, better baselines, Doppler
and coded-BER sweeps.

What you get: named **co-authorship** for substantive work, a public artefact
you can show in interviews, a reference letter, and line-by-line review from
someone who built the rest of the tile. You teach what you know in reviews and
notes; I teach what I know. That is the trade.

What I am **not** looking for: CV collectors, title seekers, or people who want
a certificate for showing up. The trial task is real work, and it is unpaid.

**5–8 h/week, remote, async, 12 weeks.** Shortlisted people get a scoped 4-hour
task before either of us commits.

How selection works, so nobody is surprised:

**4-line email → 20-min call → 4-hour scoped task, reviewed as a PR → two-week
mutual trial.** No task, no offer. The task is unpaid, like the work.

Stack you would touch: **SystemVerilog · Verilator · Yosys/ABC · sky130 HD ·
PyTorch · NumPy · Make · GitHub Actions.**

To apply, email **mayankjain1815@gmail.com** with subject
**`AERA-1 — <role>`** and four lines: role, one thing you built + the
command/link that proves it, hours/week, and start date — plus a line confirming
you were selected for the NVIDIA 6G Developer Program. I reply within 24 h.

Independent project using NVIDIA Aerial/NGC and open PDKs — not an NVIDIA role.

#6G #RTL #SystemVerilog #ASIC #OpenSource #Wireless #DSP #PhysicalDesign #AI

---

## Short version (reposts / groups)

Building **AERA-1**, an open AI-native 6G PHY receive tile: learned channel
estimation → bit-exact RTL → measured sky130 area. 1.28 M RTL outputs, 0
mismatches; attention tile at 22 cycles/window.

Recruiting **volunteer** collaborators — RTL/verification (priority), PD/infra
(OpenLane/OpenSTA), part-time ML/PHY. Open only to people selected for the
**NVIDIA 6G Developer Program**. **No salary or stipend**; the trade is
knowledge-sharing, co-authorship and a public artefact. 5–8 h/week, remote, 12
weeks.

Email **mayankjain1815@gmail.com**, subject `AERA-1 — <role>`, with: role, one
thing you built + proof, hours/week, start date, and NVIDIA 6G Developer Program
selection. Details in comments.

#6G #RTL #ASIC #OpenSource

---

## First comment (put the link here)

Role details, evidence and terms:
<https://github.com/mayankjain1815-commits/aera-1/blob/main/docs/join.md>

Applications: **mayankjain1815@gmail.com** — subject `AERA-1 — <role>`.
Open only to people selected for the NVIDIA 6G Developer Program.

Happy to answer technical questions in the comments — especially "which number
would you not trust yet?" That is the conversation I want.

---

## Notes before posting

- Repo is public and `docs/join.md` is on `main` (checked). The first-comment
  link above is live; no placeholder to replace.
- Attach `docs/assets/aera-1-recruiting.png` (2400×1254). It already carries the
  stack, the four stages, the email CTA and the eligibility line, so the image
  and the text agree word for word.
- Keep the "volunteer, no salary" line in the body, not buried. It filters the
  wrong applicants and protects you from "you never said it was unpaid"
  conversations later.
- Do **not** say "NVIDIA 6G team", "hiring", or "job" — it is an independent
  collaboration. The disclaimer line stays.
- Post Tuesday–Thursday morning in your timezone; reply to every comment within
  a few hours on day 1.
- If volume is high, reply with a single paragraph: thanks + the four-line
  format + the email address. Do not pre-screen by CV.
