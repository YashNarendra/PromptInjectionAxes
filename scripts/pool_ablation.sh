#!/bin/bash
set -eo pipefail
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
export HF_HOME=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_TOKEN="${HF_TOKEN:-}"
# HF auth: reuse token from shared Jupyter launcher
if [ -z "$HF_TOKEN" ] && [ -f /home/azureuser/start_jupyter.sh ]; then
  export HF_TOKEN=$(grep -oE "hf_[A-Za-z0-9_]+" /home/azureuser/start_jupyter.sh | head -1)
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi
export PATH=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin:$PATH
export PYTHONPATH=/home/azureuser/projects/ExplanationdirectVsIndirectPaper/src
PY=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin/python3
mkdir -p logs
for POOL in last1 last8 mean; do
  echo "=== POOL=$POOL $(date -Is) ===" | tee -a logs/pool_ablation.log
  POOL=$POOL $PY src/extract.py --model llama-2-7b 2>&1 | tee -a logs/pool_ablation_${POOL}.log
  POOL=$POOL $PY src/fit_eval.py --model llama-2-7b --seed 42 2>&1 | tee -a logs/pool_ablation_${POOL}.log
  mv results/llama-2-7b_seed42.json results/llama-2-7b_seed42_pool-${POOL}.json
done
echo "=== DONE $(date -Is) ===" | tee -a logs/pool_ablation.log
