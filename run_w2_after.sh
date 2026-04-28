#!/usr/bin/env bash
# Wait for W1 extraction (PID arg) to finish, then run W2 sweep.
set -e
W1_PID="$1"
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
source .envrc

echo "[queue] waiting for W1 PID=$W1_PID"
while kill -0 "$W1_PID" 2>/dev/null; do
  sleep 60
done
echo "[queue] W1 done at $(date)"

rm -f results/*classbalance*
for MODEL in llama-2-7b llama-3.1-8b; do
  for SEED in 42 43 44 45 46; do
    echo "=== $MODEL seed=$SEED $(date +%H:%M:%S) ==="
    python src/class_balance.py --model "$MODEL" --seed "$SEED" 2>&1 | grep -v -E "FutureWarning|weights_only" | tail -8
  done
done
echo "=== W2 DONE $(date) ==="
ls -la results/*classbalance*
