#!/usr/bin/env bash
# Copy the three verified datasets (about 30 MB) to the GPU server with scp -O.
# Usage: scripts/push_datasets.sh [host] [remote_dir]
set -euo pipefail
HOST="${1:-chipnexus-eda-srv1}"
REMOTE="${2:-/home/amousavi/sota-embedding-bench/datasets}"   # ASSUMPTION: adjust for your server layout
cd "$(dirname "$0")/.."
ssh "$HOST" "mkdir -p '$REMOTE'"
for d in hdl-instantiation cosqa-dedup csn-python; do
  scp -O -r "datasets/$d" "$HOST:$REMOTE/"
done
echo "Pushed. Verify on the server: docker compose run --rm bench verify-datasets"
