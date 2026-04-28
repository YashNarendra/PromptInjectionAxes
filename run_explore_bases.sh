#!/usr/bin/env bash
# Within-family base-model sweep.
# Training set sizes are canonical (full Zenity 4k+1k+1k per class; XPIA 8k train + 1k val).
# Held-out test trimmed to 100 mal + 100 ben (vs. full 17k mal + 605 ben for instruct rows).
# This reduces XPIA extraction from ~28k -> ~10k prompts (40 min -> ~14 min).
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
source .envrc

WAIT_PIDS=("$@")
for pid in "${WAIT_PIDS[@]}"; do
  echo "[explore] waiting for PID=$pid"
  while kill -0 "$pid" 2>/dev/null; do sleep 30; done
  echo "[explore] PID=$pid done at $(date -u)"
done

# Canonical training (XPIA 8k mal + 800 ben, full Zenity), held-out test = 1000/class.
#   xm = 8000 train + 1000 val + 1000 held = 10000
#   xb =  800 train +  200 val + 1000 held =  2000
export XPIA_LIMIT_MAL=10000
export XPIA_LIMIT_BEN=2000

MODELS=(llama-3.1-8b-base qwen2.5-7b-base qwen2-7b-base)

for m in "${MODELS[@]}"; do
  echo "=========================================="
  echo "[explore] === $m === $(date -u)"
  echo "=========================================="
  echo "[explore] extract $m  XPIA_LIMIT_MAL=$XPIA_LIMIT_MAL XPIA_LIMIT_BEN=$XPIA_LIMIT_BEN"
  python src/extract.py --model "$m" 2>&1 | grep -v -E "FutureWarning|weights_only" | tail -200
  echo "[explore] fit_eval $m"
  python src/fit_eval.py --model "$m" --seed 42 2>&1 | grep -v -E "FutureWarning|weights_only" | tail -50
done

echo "[explore] all done at $(date -u)"


