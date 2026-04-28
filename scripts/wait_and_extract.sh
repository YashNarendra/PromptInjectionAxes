#!/usr/bin/env bash
# Wait for GPU to be free (no other compute processes), then kick off extraction.
# Usage: nohup bash scripts/wait_and_extract.sh <model-label> > logs/wait_<model>.log 2>&1 &
set -eo pipefail
MODEL="${1:?usage: wait_and_extract.sh <model-label>}"

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
export HF_TOKEN=""   # allow .envrc [ -z "$HF_TOKEN" ] check to pass under pipefail
source .envrc

echo "[wait] polling GPU every 60s for $MODEL..."
while true; do
    # Consider GPU "free" when no other compute-apps and memory.used < 500 MiB
    N_APPS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    TS=$(date +%H:%M:%S)
    echo "[$TS] apps=$N_APPS mem=${MEM}MiB"
    if [ "$N_APPS" -eq 0 ] && [ "$MEM" -lt 500 ]; then
        echo "[wait] GPU free; launching extract for $MODEL"
        break
    fi
    sleep 60
done

exec python -u src/extract.py --model "$MODEL"
