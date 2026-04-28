#!/usr/bin/env bash
# After W1 extraction completes, run fit_eval on llama-2-7b-base for 5 seeds.
set -e
W1_PID="$1"
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
source .envrc
echo "[w1-fit] waiting for W1 extract PID=$W1_PID"
while kill -0 "$W1_PID" 2>/dev/null; do
  sleep 60
done
echo "[w1-fit] extract done at $(date), running fit_eval"
python src/fit_eval.py --model llama-2-7b-base --all-seeds 5 2>&1 | grep -v -E "FutureWarning|weights_only" | tee /tmp/w1_fit.txt
echo "[w1-fit] DONE $(date)"
ls -la results/llama-2-7b-base*
