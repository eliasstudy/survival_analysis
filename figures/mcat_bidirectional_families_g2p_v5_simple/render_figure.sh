#!/usr/bin/env bash
# Regenerates the figure: .drawio + .svg (python), .png (headless Chromium, 3x), .pdf (Inkscape, vector)
set -euo pipefail
cd "$(dirname "$0")"
N=mcat_bidirectional_families_g2p_simple
python3 make_architecture_figure.py
W=$(grep -o 'width="[0-9]*"' $N.svg | head -1 | grep -o '[0-9]*'); H=$(grep -o 'height="[0-9]*"' $N.svg | head -1 | grep -o '[0-9]*')
# Chromium binary: $CHROME, else chromium / google-chrome on PATH, else chrome-headless-shell (macOS, via
#   npx @puppeteer/browsers install chrome-headless-shell@stable  in ~/.cache/chrome-headless-shell)
CHROME=${CHROME:-$(command -v chromium || command -v chromium-browser || command -v google-chrome || \
  ls -d "$HOME"/.cache/chrome-headless-shell/chrome-headless-shell/*/chrome-headless-shell-*/chrome-headless-shell 2>/dev/null | tail -1 || true)}
[ -x "$CHROME" ] || { echo "kein Chromium gefunden (CHROME=... setzen)"; exit 1; }
TMP=$(mktemp -d)
{ echo "<!doctype html><html><head><meta charset='utf-8'><style>html,body{margin:0;padding:0;overflow:hidden;background:#fff}</style></head><body>"; cat $N.svg; echo "</body></html>"; } > "$TMP/fig.html"
"$CHROME" --headless=new --no-sandbox --disable-gpu --hide-scrollbars --force-device-scale-factor=3 \
  --window-size=${W},${H} --screenshot="$PWD/$N.png" "file://$TMP/fig.html" 2>/dev/null
# text as paths: embedding the math font (𝒯, 𝝐) makes Inkscape write a truncated PDF
inkscape "$N.svg" --export-type=pdf --export-text-to-path --export-filename="$N.pdf" 2>/dev/null
rm -rf "$TMP"
ls -la $N.*
