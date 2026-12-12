# Reporting system — AERA-1

## Why

Every work session should leave a trace that answers three audiences:
1. **You** — what changed, why, and what's blocked.
2. **A recruiter or non-technical person** — plain-English summary (see `docs/FAQ.md`).
3. **An RTL / verification engineer** — exact numbers, commands, before/after.

## Files

| File | Purpose | Updated |
|------|---------|---------|
| `docs/daily/YYYY-MM-DD.md` | Per-session work log | Every session |
| `docs/DECISIONS.md` | Decision register: what, why, rejected alternatives, labels | When a decision changes |
| `docs/FAQ.md` | Plain-English Q&A for recruiters / non-technical people | When a new question comes up |
| `docs/daily/README.md` | This file | When the system changes |

## Daily report format

Each `docs/daily/YYYY-MM-DD.md` follows this structure:

```markdown
# Daily work log — YYYY-MM-DD

## What we did
(table: item | detail)

## Workflow changes
(what tool/script/command changed and why)

## Numbers
(table: metric | value | source)

## Blockers / open questions
(bulleted, with owner and doc reference)

## Why we did this
(one sentence per change, linking to decisions when relevant)
```

## Rules

- **Every number is script-generated.** If it appears in a report, it comes from `chip/RESULTS.md`, `scripts/reproduce.sh`, or CI output — never hand-typed.
- **Measured vs projected is always labelled.** sky130 area is measured; Fmax/power are projected until an OpenLane run replaces them.
- **Negative results are reported.** A failed experiment goes in the log the same way a success does.
- **No secrets in git.** NGC service keys, AWS credentials, and selection emails never get committed. `notes/candidates.csv` is gitignored.
- **Decisions go in `docs/DECISIONS.md`**, not buried in chat.

## Cadence (Mon/Wed/Fri)

- **Mon** — plan: what we intend to finish this week.
- **Wed** — blockers: what stopped us, who can unblock it.
- **Fri** — demo: one number (BER, cells, cycles, area) that moved this week.

## Who writes it

Whoever ran the session. If only one person is working, that person writes it. When the first teammate joins, each owner logs their own track and the lead consolidates Friday.
