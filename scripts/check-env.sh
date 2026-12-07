#!/usr/bin/env bash
# Health check for the NVIDIA 6G workspace.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ok()   { printf "  \033[32m✓\033[0m %s\n" "$1"; }
bad()  { printf "  \033[31m✗\033[0m %s\n" "$1"; }
warn() { printf "  \033[33m!\033[0m %s\n" "$1"; }
have() { command -v "$1" >/dev/null 2>&1; }

echo "=== Host ==="
echo "  OS:   $(sw_vers -productName 2>/dev/null || uname -s) $(sw_vers -productVersion 2>/dev/null || uname -r)"
echo "  Arch: $(uname -m)"
echo "  Root: $ROOT"

echo "=== Toolchain ==="
for t in git git-lfs gh python3 brew curl; do
  if have "$t"; then ok "$t  $($t --version 2>&1 | head -1)"; else bad "$t missing"; fi
done

echo "=== NVIDIA runtime (expected missing on macOS) ==="
if have nvidia-smi; then ok "nvidia-smi: $(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd, -)"; else warn "nvidia-smi missing (CUDA needs a Linux NVIDIA host)"; fi
if have nvcc; then ok "nvcc: $(nvcc --version | tail -1)"; else warn "nvcc missing"; fi
if have docker; then ok "docker: $(docker --version)"; else warn "docker missing (needed on the GPU host)"; fi
if have ngc; then ok "ngc: $(ngc --version 2>&1 | head -1)"; else warn "ngc CLI missing (see docs/ngc-onboarding.md)"; fi

echo "=== Python environment ==="
if [ -x "$ROOT/.venv/bin/python" ]; then
  ok "venv: $("$ROOT/.venv/bin/python" -V 2>&1)"
  if "$ROOT/.venv/bin/python" -c "import aodt_client" >/dev/null 2>&1; then
    ok "aodt_client $("$ROOT/.venv/bin/python" -c "import importlib.metadata as m;print(m.version('aodt_client'))")"
  else
    bad "aodt_client not importable"
  fi
else
  bad "no .venv (run: python3 -m venv .venv && ./.venv/bin/pip install aodt_client)"
fi

echo "=== Repos ==="
for d in "$ROOT"/repos/*/; do
  name="$(basename "$d")"
  if [ -d "$d/.git" ]; then
    dirty="$(git -C "$d" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
    lfs="$(git -C "$d" lfs ls-files 2>/dev/null | wc -l | tr -d ' ')"
    sub="$(git -C "$d" submodule status 2>/dev/null | wc -l | tr -d ' ')"
    if [ "$dirty" = "0" ]; then ok "$name — clean, lfs=$lfs submodules=$sub"; else warn "$name — $dirty uncommitted change(s)"; fi
  else
    bad "$name — not a git repo"
  fi
done

echo "=== NGC state ==="
if [ -f "$HOME/.ngc/config" ]; then ok "~/.ngc/config present"; else warn "not configured yet"; fi
