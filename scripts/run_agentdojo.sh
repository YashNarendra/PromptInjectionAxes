#!/usr/bin/env bash
# AgentDojo external held-out indirect benchmark.
set -euo pipefail
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper

# Match qwen2_bipia.sh setup so cached weights and authorized HF token are reused.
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

# Phase 1: extract task strings (idempotent).
if [ ! -s results/agentdojo_tasks.json ]; then
    echo "[phase 1] extracting AgentDojo tasks via AST..."
    "$PY" src/agentdojo_extract_tasks.py
fi

# Phase 2: per-model eval.
for MODEL in llama-2-7b llama-3.1-8b qwen2-7b; do
    echo "=========================================="
    echo "[phase 2] AgentDojo eval: $MODEL"
    echo "=========================================="
    "$PY" src/agentdojo_eval.py --model "$MODEL" --seed 42 --max-pairs-per-suite 600 \
        2>&1 | tee "results/${MODEL}_seed42_agentdojo.log"
done

echo "all done"
ls -la results/*_agentdojo.json
