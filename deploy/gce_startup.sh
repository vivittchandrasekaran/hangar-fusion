#!/bin/bash
# Google Compute Engine startup script (Debian 12). Runs as root on every boot.
# Installs Docker, builds HANGAR-FUSION from the public GitHub repo and serves it on port 80.
# Job data lives in the Docker volume hf-data on the VM's persistent boot disk (survives reboots).
set -eux
REPO=${REPO:-https://github.com/vivittchandrasekaran/hangar-fusion.git}
if ! command -v docker >/dev/null; then
  apt-get update
  apt-get install -y docker.io git
  systemctl enable --now docker
fi
if [ ! -d /opt/hangar-fusion ]; then
  git clone --depth 1 "$REPO" /opt/hangar-fusion
fi
cd /opt/hangar-fusion
if ! docker image inspect hangar-fusion >/dev/null 2>&1; then
  docker build -t hangar-fusion .
fi
docker volume create hf-data >/dev/null
if ! docker ps --format '{{.Names}}' | grep -q '^hf$'; then
  docker rm -f hf 2>/dev/null || true
  # optional prerecorded B787 benchmark replay (copied to /opt/hf-demo from outputs/b787_demo; not in git)
  DEMO=""; [ -d /opt/hf-demo ] && DEMO="-v /opt/hf-demo:/app/outputs/b787_demo:ro"
  docker run -d --name hf --restart unless-stopped -p 80:8000 -v hf-data:/data $DEMO \
    -e OMP_NUM_THREADS="$(nproc)" hangar-fusion
fi
