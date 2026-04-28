#!/usr/bin/env bash
# Wait for GPU to free up (W2 finishes) then launch W1 extraction.
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
source .envrc
echo "[wait] polling GPU..."
while true; do
  used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}')
  if [ "$used" -lt 200 ]; then
    echo "[wait] GPU free (used=${used} MiB), launching extraction"
    break
  fi
  sleep 30
done
setsid nohup python src/extract.py --model llama-2-7b-base </dev/null >/tmp/extract_l2base.log 2>&1 &
EXTRACT_PID=$!
echo "PID=$EXTRACT_PID"
disown
sleep 2
