#!/usr/bin/env bash
# AgentDojo external held-out indirect benchmark — REAL runtime traces version.
set -euo pipefail
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper

export HF_HOME=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
if [ -z "${HF_TOKEN:-}" ] && [ -f /home/azureuser/start_jupyter.sh ]; then
    HF_TOKEN=$(grep -oE "hf_[A-Za-z0-9_]+" /home/azureuser/start_jupyter.sh | head -1)
    export HF_TOKEN
    export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi

export PATH=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin:$PATH
export PYTHONPATH=/home/azureuser/projects/ExplanationdirectVsIndirectPaper/src
PY=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin/python3

for MODEL in llama-2-7b llama-3.1-8b qwen2-7b; do
    echo "=========================================="
    echo "[real-traces] $MODEL"
    echo "=========================================="
    "$PY" src/agentdojo_real_eval.py --model "$MODEL" --seed 42 --max-pairs-per-suite 1000 \
        2>&1 | tee "results/${MODEL}_seed42_agentdojo_real.log"
done
echo "all done"
ls -la results/*_agentdojo_real.json
