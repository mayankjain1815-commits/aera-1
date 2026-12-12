# Decision register — AERA-1

Format: `YYYY-MM-DD · decision · why · rejected alternatives · labels`

## 2026-12-12 · Recruiting card is print-style, script-generated, no AI art

**Why:** The first card was a dark-gradient "AI-glow" image that looks generic and cannot be audited — a number on it could be invented by the image model with no trace. The new card is paper/ink/one accent, every figure plotted from `aera-1-ber.csv` (transcribed from `chip/RESULTS.md`), rendered by headless Chrome so the text is exact DOM text.

**Rejected:** dark navy/cyan AI-glow card; Higgsfield photoreal route (user's session is in another browser the agent can't drive; image models on this account are out of balance).

**Labels:** measured (not projected) · script-generated · auditable

## 2026-12-11 · Lane-parallel attention tile (22 cycles) is the throughput point; serialized is the area point

**Why:** `attention_lanes` runs 22 cycles/window at 106,660 cells / 0.686 mm² — 48× faster than serialized. The time-shared LUT variant (`attention_lanes_ts`) saves only 8.9 % area but costs 40 cycles and needs 4 tiles at target throughput, so area×time is 69 % worse. Recorded as a deliberate negative result.

**Rejected:** LUT time-sharing as the primary tile.

**Labels:** measured · negative result kept

## 2026-12-11 · Card image must not look "AI generic"

**Why:** A recruiter scrolling LinkedIn dismisses generic dark-gradient AI art in a fraction of a second. The print-style poster (hero `+1.87 dB`, real BER chart, real schedule) stops the scroll because it looks like evidence, not illustration.

**Rejected:** Higgsfield render composited with local text (blocked on auth); anything with a gradient background.

**Labels:** unique · stages visible · stack visible

## 2026-12-10 · Recruiting is unpaid, knowledge-sharing only

**Why:** Stated up front so nobody applies expecting a salary or equity. The trade is co-authorship, a public artefact, a reference letter, and line-by-line review.

**Rejected:** offering stipend or equity.

**Labels:** unpaid · eligibility-gated

## 2026-12-10 · Applications go to mayankjain1815@gmail.com, subject `AERA-1 — <role>`, four lines

**Why:** Simple, searchable, no portal to maintain. Four lines: role, one thing built + proof link/command, hours/week, start date — plus a line confirming NVIDIA 6G Developer Program selection.

**Labels:** email-based · eligibility-gated

## 2026-12-10 · Eligibility is NVIDIA 6G Developer Program members only; screenshot/selection email OK, never IDs or keys

**Why:** Shared baseline of tools, access and intent. Never ask for credentials.

**Labels:** eligibility-gated · no-secrets

## 2026-12-09 · Org name stays `mayank-6g-dev`; cloud GPU target (NGC vs AWS) undecided

**Labels:** undecided
