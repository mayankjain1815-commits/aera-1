#!/usr/bin/env bash
# Render the AERA-1 cards from docs/assets/gen-cards.py.
#
#   scripts/render-cards.sh
#
# Render rules that matter for sharpness:
#   * integer device scale only (1x and 2x) -- never a fractional factor, and
#     never a CSS zoom, because Chrome rasterises glyphs at the zoomed size and
#     letter fragments drop out
#   * the 2x shot is the upload asset; it is not resampled afterwards
#
# Judge sharpness on the PNG, never on the HTML in a browser pane.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
A="$ROOT/docs/assets"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"

[[ -x "$CHROME" ]] || { echo "error: Chrome not found (set CHROME=...)" >&2; exit 2; }

python3 "$A/gen-cards.py"

render() { # html out.png scale
  "$CHROME" --headless=new --disable-gpu --hide-scrollbars \
    --force-device-scale-factor="$3" --window-size=1200,627 \
    --screenshot="$2" "file://$A/$1" >/dev/null 2>&1
}

# 2x = 2400x1254, the upload asset (no resampling)
render aera-1-card-poster.html    "$A/aera-1-recruiting.png"             2
render aera-1-card-datasheet.html "$A/aera-1-recruiting-datasheet.png"   2

# 1x = 1200x627, LinkedIn's own preview size (no resampling)
render aera-1-card-poster.html    "$A/aera-1-recruiting-1200x627.png"    1
render aera-1-card-datasheet.html "$A/aera-1-recruiting-datasheet-1200x627.png" 1

for f in aera-1-recruiting aera-1-recruiting-1200x627 \
         aera-1-recruiting-datasheet aera-1-recruiting-datasheet-1200x627; do
  printf '%-42s %s\n' "$f.png" \
    "$(sips -g pixelWidth -g pixelHeight "$A/$f.png" | awk '/pixel/{printf "%s ", $2}')"
done
