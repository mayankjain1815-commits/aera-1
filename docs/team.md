# Team, roles and operating rules

## Short answer on "should we form a team?"

**Yes — but small and skill-driven, not for appearances.** For this project the
useful size is **3 people, maximum 5**. The bottleneck is RTL verification and
physical design, not ideas. A 10-person team with two active people is worse
than three people with clear ownership.

If you can only recruit one person, recruit **RTL / verification**. That is the
critical path in `chip/ROADMAP.md`.

Important distinction:

- **GitHub** is where code is written, reviewed and merged.
- **NGC Teams** only gate access to this org's private registry artefacts.
- They are *not* the same roster and do not need to match 1:1.

---

Public role page: `docs/join.md` · post copy: `docs/linkedin-post.md` ·
selection funnel and rubric: `docs/recruiting.md`.

## Roles

| Role | Owns | Deliverable | Suggested load |
|---|---|---|---|
| **Lead / systems & DSP** (you) | `chip/model/`, `chip/ARCHITECTURE.md`, integration, paper | Working link-level model, design contract, final write-up | 50–60 % |
| **RTL & verification** | `chip/rtl/`, testbenches, lint, co-sim | Bit-exact tiles with exhaustive/random evidence | 30–40 % |
| **Physical design & infra** | `chip/synth/`, `scripts/`, CI, GPU host | Area/Fmax/power numbers, one-command reproduction | 20–30 % |
| **ML / PHY research** *(optional)* | `research/`, channel models, baselines, coded BLER | Honest baselines and generality checks | 10–20 % |
| **Docs & reproducibility** *(optional, shareable)* | `chip/RESULTS.md`, `chip/PAPER.md`, figures | Every number traceable to a command | 10 % |

One person may hold two roles in the first month. No role may be unowned.

## Ownership map

Changes to a path need the owner's review:

| Path | Owner |
|---|---|
| `chip/model/`, `chip/ARCHITECTURE.md`, `chip/PAPER.md` | Lead / systems |
| `chip/rtl/`, `chip/bittrue/` | RTL / verification |
| `chip/synth/`, `scripts/`, `.github/` | PD / infra |
| `research/`, `notes/` | ML / PHY (or lead until filled) |
| `docs/`, `STATUS.md`, `PLAN.md` | Lead |

`CODEOWNERS` enforces this once the repo is on GitHub.

---

## Operating rules (the contract)

1. **One source of truth.** Code, data and results live in this repo. No
   "final_v2" files in chat.
2. **Every number is generated.** If it is in `RESULTS.md`, a script must
   reproduce it. Hand-typed numbers are bugs.
3. **Measured vs projected is labelled.** Never blur the two. No claiming
   silicon, tape-out or real-time Aerial runs that did not happen.
4. **Short-lived branches + PRs.** `main` is always green. One approval before
   merge once there is more than one person.
5. **Definition of done** (below) is required for every artefact.
6. **One owner per area.** Anyone may propose a change; the owner approves it.
7. **Secrets never enter git.** Personal API keys per person, service keys per
   machine, rotate every 90 days (`docs/ngc-org-admin.md`).
8. **Weekly cadence, written down.** Monday plan, Friday demo with a number and
   an artefact. Async notes in `notes/log/YYYY-MM-DD.md`.
9. **Failures are reported, not hidden.** A negative result that is measured is
   a result. `neurorx_robust.pt` being worse and discarded is an example.
10. **Respect upstream.** NVIDIA's Aerial repos do not accept external
    contributions; keep our work here and never open PRs against them.

## Git workflow

```text
main                      always reproducible
feat/<area>-<short>       new capability      e.g. feat/rtl-attention
fix/<area>-<short>        bug fix             e.g. fix/requant-overflow
exp/<question>            experiment          e.g. exp/64qam-generality
docs/<short>              documentation
```

Commit message: `area: imperative summary` — e.g.
`rtl: add windowed-attention tile`, `model: measure 256-QAM generality`.

PR must contain:

- what changed and why (2–4 lines),
- the exact command that verifies it,
- the measured before/after number if it changes behaviour,
- a note on what is *not* covered.

Review SLA: 24 h on weekdays. If a review is blocking, ping in the team channel
rather than merging unreviewed.

## Cadence

| When | What | Output |
|---|---|---|
| Mon 15 min | Plan the week against `PLAN.md` | 3 committed outcomes |
| Wed 15 min | Blockers only | Escalations, owner assigned |
| Fri 30 min | Demo | One number + one artefact, recorded in `notes/log/` |
| Daily (async) | 3 lines: done / next / blocked | `notes/log/YYYY-MM-DD.md` |

## Definition of done

An artefact is done only when all five are true:

- [ ] Code merged to `main`.
- [ ] A test proves it (unit test, co-sim, or exhaustive check).
- [ ] A command reproduces the result from a clean checkout.
- [ ] The doc/table is updated with the **measured** number, labelled measured.
- [ ] Limitations are written down.

## Onboarding a new member (day 1)

1. They create their **own** NVIDIA account (never share yours).
2. You invite them from **NGC → Users** as `User`, and add them to
   `aera-core` or `aera-read` per the access matrix.
3. You add them to the GitHub repo (write for core, read for reviewers).
4. They run:
   ```bash
   git clone <repo> && cd nvidia-6g
   ./scripts/check-env.sh
   ./.venv/bin/python chip/model/test_model.py
   ```
5. They read `chip/ARCHITECTURE.md`, `chip/RESULTS.md`, `PLAN.md` and this doc.
6. First PR: a small docs fix — proves the pipeline end to end.
7. They take ownership of **one** backlog item with a date.

## Offboarding

- Remove from NGC **Users** and **Teams**; revoke service keys they created.
- Remove GitHub access.
- Rotate any shared credential they could see.
- Check **Activity Logs** for the period after removal.
- Archive their branches; keep their commits (history is evidence).

## What we will not do

- Shared passwords or one login for the team.
- Personal API keys on a shared GPU host.
- Direct pushes to `main` once the team is > 1.
- Unlabelled or hand-typed numbers.
- Pull requests to NVIDIA's Aerial repos.
- A "team" that exists only on paper.
