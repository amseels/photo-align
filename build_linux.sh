#!/usr/bin/env bash
# Build a single-file Linux executable: dist/PhotoAlign
set -euo pipefail
cd "$(dirname "$0")"
# Qt needs libxcb-cursor0; bundle it so the app also starts where it is not installed.
if ! ls vendor/linux/libxcb-cursor.so.0 >/dev/null 2>&1; then
    tmp=$(mktemp -d)
    (cd "$tmp" && apt-get download libxcb-cursor0 && dpkg-deb -x libxcb-cursor0_*.deb ex)
    mkdir -p vendor/linux
    cp -L "$tmp"/ex/usr/lib/x86_64-linux-gnu/libxcb-cursor.so.0 vendor/linux/
    rm -rf "$tmp"
fi
python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt pyinstaller==6.22.3
.venv/bin/pyinstaller --noconfirm --clean PhotoAlign.spec
echo "Selesai: dist/PhotoAlign"
