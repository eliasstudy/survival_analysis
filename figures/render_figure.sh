#!/usr/bin/env bash
# Regenerates the figure: .drawio + .svg (python), .png (headless Chromium, 3x), .pdf (Inkscape, vector)
set -euo pipefail
cd "$(dirname "$0")"
N=mcat_bidirectional_architecture
python3 make_architecture_figure.py
W=$(grep -o 'width="[0-9]*"' $N.svg | head -1 | grep -o '[0-9]*'); H=$(grep -o 'height="[0-9]*"' $N.svg | head -1 | grep -o '[0-9]*')
TMP=$(mktemp -d)
{ echo "<!doctype html><html><head><meta charset='utf-8'><style>html,body{margin:0;padding:0;overflow:hidden;background:#fff}</style></head><body>"; cat $N.svg; echo "</body></html>"; } > "$TMP/fig.html"
chromium --headless=new --no-sandbox --disable-gpu --hide-scrollbars --force-device-scale-factor=3 \
  --window-size=${W},${H} --screenshot="$PWD/$N.png" "file://$TMP/fig.html" 2>/dev/null
inkscape "$N.svg" --export-type=pdf --export-filename="$N.pdf" 2>/dev/null
rm -rf "$TMP"
ls -la $N.*
