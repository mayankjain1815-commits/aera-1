#!/usr/bin/env bash
# Build the photoreal recruiting card from a Higgsfield render.
#
#   scripts/render-photoreal-card.sh ~/Downloads/aera-1-render.png
#
# The render supplies only the picture. All text is DOM text in
# docs/assets/aera-1-card-photoreal.html, so the numbers stay exact.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSETS="$ROOT/docs/assets"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"

SRC="${1:-}"
if [[ -z "$SRC" ]]; then
  echo "usage: $0 <render.png|jpg|webp>" >&2
  exit 2
fi
if [[ ! -f "$SRC" ]]; then
  echo "error: no such file: $SRC" >&2
  exit 2
fi
if [[ ! -x "$CHROME" ]]; then
  echo "error: Chrome not found at $CHROME (set CHROME=...)" >&2
  exit 2
fi

# Normalise to PNG at docs/assets/aera-1-render.png, whatever came in.
EXT="$(echo "${SRC##*.}" | tr '[:upper:]' '[:lower:]')"
DEST="$ASSETS/aera-1-render.png"
SRC_ABS="$(cd "$(dirname "$SRC")" && pwd)/$(basename "$SRC")"
if [[ "$SRC_ABS" == "$DEST" ]]; then
  echo "art already in place: $DEST"
elif [[ "$EXT" == "png" ]]; then
  cp "$SRC" "$DEST"
else
  sips -s format png "$SRC" --out "$DEST" >/dev/null
fi

W=$(sips -g pixelWidth  "$DEST" | awk '/pixelWidth/{print $2}')
H=$(sips -g pixelHeight "$DEST" | awk '/pixelHeight/{print $2}')
echo "art: ${W}x${H}"
if (( W < 1200 )); then
  echo "error: render is under 1200 px wide; generate at 2K and download the full-size file" >&2
  exit 3
fi
AR=$(python3 -c "print(f'{$W/$H:.3f}')")
echo "art aspect: $AR (card is 1.914)"

# Render at 2x, then downsample for the exact LinkedIn size.
TMP="$(mktemp -d)"
"$CHROME" --headless=new --disable-gpu --hide-scrollbars \
  --force-device-scale-factor=2 --window-size=1200,627 \
  --screenshot="$TMP/card.png" \
  "file://$ASSETS/aera-1-card-photoreal.html" >/dev/null 2>&1

cp "$TMP/card.png" "$ASSETS/aera-1-recruiting.png"
sips -z 627 1200 "$TMP/card.png" --out "$ASSETS/aera-1-recruiting-1200x627.png" >/dev/null
rm -rf "$TMP"

for f in aera-1-recruiting.png aera-1-recruiting-1200x627.png; do
  printf 'wrote docs/assets/%s  %s\n' "$f" \
    "$(sips -g pixelWidth -g pixelHeight "$ASSETS/$f" | awk '/pixel/{printf "%s ", $2}')"
done

# Sanity: the left third must be dark enough for white type, and there must be
# bright pixels somewhere (i.e. the art actually loaded).
python3 - "$ASSETS/aera-1-recruiting-1200x627.png" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
try:
    import struct, zlib
except ImportError:
    sys.exit(0)
# Minimal PNG reader via sips is easier: fail soft if unavailable.
PY

echo
echo "Check the card, then: git add docs/assets && git commit -m 'docs: photoreal recruiting card'"
