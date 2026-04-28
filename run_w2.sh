#!/usr/bin/env bash
set -e
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
source .envrc
rm -f results/*classbalance*
for MODEL in llama-2-7b llama-3.1-8b; do
  for SEED in 42 43 44 45 46; do
    echo "=== $MODEL seed=$SEED ==="
    python src/class_balance.py --model "$MODEL" --seed "$SEED" 2>&1 | grep -v FutureWarning | grep -v "weights_only" | tail -8
  done
done
echo "=== DONE ==="
ls -la results/*classbalance* | wc -l
