# NGC onboarding (NVIDIA Cloud Account) — exact steps

Source: the "Your NVIDIA 6G Developer program application has been approved"
email. Do these in order; don't skip step 4, it's the one people miss.

## 0. Which inbox
The approval went to **`1ds25ee073@dsce.edu.in`**. Sign in to that mailbox
(browser, phone, or mail app) — the invitation is sent there.

## 1. Accept the NGC invite
- Look for an email titled **"Welcome to NVIDIA NGC"** from
  **`noreply-ngc@nvidia.com`**.
- Click **ACCEPT INVITATION AND SIGN IN** inside it.
- If it's missing, check Spam/Promotions and search `from:noreply-ngc@nvidia.com`.

## 2. Create the NVIDIA account (only if prompted)
- If you don't have an NGC account yet, choose to create an **NGC ID** and set up
  the **NVIDIA Cloud Account** when the flow offers it.

## 3. If asked to "Select your NVIDIA Cloud Account"
- Click **Create New NVIDIA Cloud Account** (do **not** pick an existing org).
- Enter a **name unique to this program**. This name *becomes your NGC Org name*,
  so keep it lowercase, short, no spaces. Suggested: **`mayank-6g-dev`**.

## 4. Set your org explicitly (required)
- Top-right avatar → **Select your NVIDIA Cloud Account** / profile menu →
  choose the account you just created.
- Confirm the org name is shown in the top bar. If it still shows a personal
  account, the Aerial containers/services won't be visible.

## 5. Install the NGC CLI (optional but useful)
Download page (requires being signed in):
https://org.ngc.nvidia.com/setup/installers/cli

macOS / Linux:
```bash
# after downloading ngccli_mac.zip (or ngccli_linux.zip)
mkdir -p ~/nvidia-6g/tools && cd ~/nvidia-6g/tools
unzip -o ~/Downloads/ngccli_mac.zip
chmod +x ngc
# macOS Gatekeeper, only if it refuses to run:
xattr -d com.apple.quarantine ngc 2>/dev/null || true
echo 'export PATH="$HOME/nvidia-6g/tools:$PATH"' >> ~/.zshrc
```

Create an API key at https://org.ngc.nvidia.com/setup/api-key, then:
```bash
ngc config set        # paste the API key, pick the org, set format json
ngc org list          # should show your new program org
ngc registry image list --org nvidia
```

> If the CLI zip download returns `401 UNAUTHORIZED`, you are not signed in /
> the org isn't selected. Redo step 4 in the browser first.

## 6. Pull the Aerial container (on the GPU host, not the Mac)
```bash
docker login nvcr.io
# username: $oauthtoken   password: <your NGC API key>
docker pull nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran:<tag>
```
Pick the tag from the catalog page:
https://catalog.ngc.nvidia.com/orgs/nvidia/teams/aerial/containers/aerial-cuda-accelerated-ran

## Verification
- [ ] Invite accepted from the `@dsce.edu.in` mailbox
- [ ] Cloud account created with a program-unique name
- [ ] Org selected in the top-right of NGC (name visible)
- [ ] `ngc org list` shows the org
- [ ] `docker login nvcr.io` succeeds on the GPU host
