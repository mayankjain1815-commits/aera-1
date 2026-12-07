#!/usr/bin/env bash
# Fast-forward every Aerial repo, re-pull LFS assets, update submodules.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/repos" || exit 1

for d in */; do
  d="${d%/}"
  [ -d "$d/.git" ] || continue
  echo "==> $d"
  git -C "$d" pull --ff-only --quiet 2>&1 | tail -2
  git -C "$d" lfs pull >/dev/null 2>&1 || echo "    (lfs pull skipped/failed)"
  if [ -f "$d/.gitmodules" ]; then
    git -C "$d" submodule update --init --recursive --depth 1 --quiet 2>&1 | tail -2
  fi
  printf "    HEAD %s  dirty=%s\n" "$(git -C "$d" rev-parse --short HEAD)" "$(git -C "$d" status --porcelain | wc -l | tr -d ' ')"
done
echo "Done."
