#!/bin/bash
set -eo pipefail
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
export HF_HOME=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
export PATH=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin:$PATH
export PYTHONPATH=/home/azureuser/projects/ExplanationdirectVsIndirectPaper/src
PY=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin/python3
mkdir -p logs figs

# Wait for any running extract/fit jobs to finish (shares GPU with qwen2 pipeline)
echo "=== scatter_fig waiting for GPU $(date -Is) ===" | tee -a logs/scatter_fig.log
while pgrep -f "qwen2_bipia.sh|pool_ablation.sh|src/extract.py|src/fit_eval.py|src/bipia_eval.py" >/dev/null; do sleep 60; done
echo "=== GPU free, rendering scatters $(date -Is) ===" | tee -a logs/scatter_fig.log

for M in llama-2-7b llama-3.1-8b qwen2-7b; do
  echo "--- scatter $M ---" | tee -a logs/scatter_fig.log
  $PY src/scatter_fig.py --model $M --seed 42 2>&1 | tee -a logs/scatter_fig.log || true
done
echo "=== scatter DONE $(date -Is) ===" | tee -a logs/scatter_fig.log
ls -la figs/ | tee -a logs/scatter_fig.log
