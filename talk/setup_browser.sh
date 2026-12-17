#!/bin/bash
# Installs the headless browser of talk/preview.py in third_party/browser (~350 MB). Run tools/setup_references.sh first.
# On a machine without root, the system libraries it misses are unpacked there too (Debian and Ubuntu).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); B=$ROOT/third_party/browser; PY=$ROOT/third_party/venv/bin/python
mkdir -p "$B/debs" && cd "$B"
uv pip install -q --python "$PY" playwright
PLAYWRIGHT_BROWSERS_PATH=$B "$PY" -m playwright install chromium-headless-shell
shell=$(find "$B" -name chrome-headless-shell -type f | head -1)
if ldd "$shell" | grep -q "not found"; then
    cd debs
    for p in libnss3 libnspr4 libatk1.0-0t64 libatk-bridge2.0-0t64 libatspi2.0-0t64 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 libasound2t64 \
        libxkbcommon0 libcups2t64 libdrm2 libxcb1 libx11-6 libxext6 libxrender1 libxi6 libavahi-client3 libavahi-common3 libwayland-server0 libxau6 libxdmcp6; do
        apt-get download "$p" > /dev/null || echo "not available: $p"
    done
    for d in *.deb; do dpkg -x "$d" "$B/root"; done
fi
echo "done"
