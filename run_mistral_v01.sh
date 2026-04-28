#!/usr/bin/env bash
# Sanity check: does Mistral-7B-v0.1 base also show the routing collapse,
# or was the v0.3 result an artifact?
# Same fast pipeline as run_explore_bases.sh.
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
source .envrc

WAIT_PIDS=("$@")
for pid in "${WAIT_PIDS[@]}"; do
  echo "[mistral-v01] waiting for PID=$pid"
  while kill -0 "$pid" 2>/dev/null; do sleep 30; done
  echo "[mistral-v01] PID=$pid done at $(date -u)"
done

export XPIA_LIMIT_MAL=10000
export XPIA_LIMIT_BEN=2000

m=mistral-7b-base-v0.1
echo "=========================================="
echo "[mistral-v01] === $m === $(date -u)"
echo "=========================================="
python src/extract.py --model "$m" 2>&1 | grep -v -E "FutureWarning|weights_only" | tail -200
echo "[mistral-v01] fit_eval $m"
python src/fit_eval.py --model "$m" --seed 42 2>&1 | grep -v -E "FutureWarning|weights_only" | tail -50

echo "[mistral-v01] done at $(date -u)"
