#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -r requirements.txt -q
.venv/bin/python scripts/make_test_objects.py
[ -f webapp/static/models/jackal.glb ] || .venv/bin/python scripts/prepare_assets.py
echo "Setup complete. Place the organiser object STL (e.g. data/b787_10.stl), then run: .venv/bin/python main.py --object data/b787_10.stl --output outputs/b787"
