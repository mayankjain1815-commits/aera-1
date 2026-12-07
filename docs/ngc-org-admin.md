# NGC organization admin — what each page is for

The org console (`https://org.ngc.nvidia.com`) is the **identity, registry and
entitlement** layer for the program. It is not a code host and it is not where
the chip work happens. Code lives in this git repo; NGC stores private
containers/models and controls who can pull them.

Left-nav pages, in the order you should set them up:

| Page | What it actually controls | What to do for this program |
|---|---|---|
| **Organization Profile** | Display name, description, logo, contact. This is what collaborators see. | Fill it in once. Name `mayank-6g-dev`, description = the 250-char bio, contact = the program email. |
| **Users** | Human members and their org role (Admin vs User). | Exactly **one Admin (you)**. Everyone else joins as **User** with their *own* NVIDIA account. |
| **Teams** | Groups used to grant access to this org's **private registry** (containers/models/resources). Not a chat/roster feature. | Create `aera-core` (push) and `aera-read` (pull). Add people per the matrix below. |
| **External User Groups** | Groups for collaborators who belong to a *different* NGC org and need access to yours. | **Leave empty** unless you actually collaborate across orgs. Time-box any access you add. |
| **IdP Groups** | Group mapping for SSO (SAML/OIDC) from an identity provider. | **Leave empty.** A 3–5 person student org does not need SSO. |
| **Activity Logs** | Audit trail: invites, role changes, key creation, registry pushes, entitlement changes. | Note a baseline today, then review **weekly**. Export before/after any access change. |
| **Service Keys** | Non-human credentials for automation/CI (as opposed to a person's API key). | One key per host/purpose, named, rotated every 90 days, never in git. |
| **Usage** | Metered consumption (compute/storage) for metered services. | Check monthly. Keep a note of what is free vs billable. |
| **Subscriptions** | Entitlements and term dates (this is where "NVIDIA AI Aerial — Active, Evaluation, 2031-12-04" lives). | Record the entitlement + term date in `STATUS.md`; flag 60 days before expiry. |

> UI labels drift between NGC releases. If a page is missing on your account,
> your role is probably `User`, not `Admin`.

---

## Set it up once (30–40 minutes)

1. **Organization Profile** — set the name to `mayank-6g-dev`, paste the short
   bio, set the contact email to the program address. Save.
2. **Users** — confirm you are the only Admin. Do **not** invite people until
   you have their personal NVIDIA account email.
3. **Teams** — create:
   - `aera-core` — registry read + write (people who publish artefacts)
   - `aera-read` — registry read only (reviewers, external collaborators)
4. **External User Groups** — nothing.
5. **IdP Groups** — nothing (no SSO configured).
6. **Service Keys** — create one named `aera-ci-<host>-YYYYMM` when you first
   need automation. Store it in the macOS Keychain or a password manager, never
   in this repo.
7. **Subscriptions** — copy the entitlement name, status, type and term date into
   `STATUS.md` §3.
8. **Activity Logs** — note today's date as the baseline; put a weekly 5-minute
   review on the calendar.

## Access matrix

| Principal | NGC Users role | Team | Registry access | Why |
|---|---|---|---|---|
| You (program lead) | Admin | `aera-core` | read + write | Owns the org and artefacts |
| RTL / verification | User | `aera-core` | read + write | Publishes bit-true co-sim artefacts |
| PD / infrastructure | User | `aera-core` | read + write | Publishes synthesis/PD results |
| ML / PHY research | User | `aera-read` | read | Consumes checkpoints, does not publish |
| Reviewer / advisor | User | `aera-read` | read | Read-only review |
| CI host | *service key* | `aera-read` | read | `docker pull` / artifact fetch |

Rule of thumb: **read is the default, write is the exception.** Nobody needs
Admin except the person who can be responsible for the whole org.

## Naming conventions

| Thing | Pattern | Example |
|---|---|---|
| Org | `<initials>-6g-dev` | `mayank-6g-dev` |
| Team | `aera-<scope>` | `aera-core`, `aera-read` |
| Service key | `aera-<purpose>-<host>-YYYYMM` | `aera-ci-aws-202612` |
| Registry path | `<org>/aera-1/<kind>/<name>:<version>` | `mayank-6g-dev/aera-1/model:neurorx-20261207` |
| Artifact version | `YYYYMMDD` or `vMAJOR.MINOR.PATCH` | `20261207`, `v0.3.0` |

## Security rules (non-negotiable)

1. One NVIDIA account per human. No shared logins.
2. Personal API keys stay personal; service keys are per-machine.
3. No credential ever enters git. `.gitignore` covers `.env`, `*.key`,
   `*.pem`; still check `git diff` before every commit.
4. Rotate service keys every 90 days and immediately after anyone leaves.
5. Least privilege: `aera-read` unless the person publishes artefacts.
6. Review Activity Logs weekly; investigate any key you did not create.
7. Remove Users and Team membership **before** the person's last day.
8. Never paste a key into a notebook, screenshot, or chat.

## Monthly 10-minute review

- [ ] Subscriptions still active; term date unchanged.
- [ ] Usage within expectation; no surprise metered spend.
- [ ] Users list = expected people; no stale invites.
- [ ] Teams list = expected membership.
- [ ] Service keys: any older than 90 days? rotate.
- [ ] Activity Logs: any unexpected action?
