#!/bin/bash
set -eo pipefail
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
export HF_HOME=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
if [ -z "${HF_TOKEN:-}" ] && [ -f /home/azureuser/start_jupyter.sh ]; then
  export HF_TOKEN=$(grep -oE "hf_[A-Za-z0-9_]+" /home/azureuser/start_jupyter.sh | head -1)
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi
export PATH=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin:$PATH
export PYTHONPATH=/home/azureuser/projects/ExplanationdirectVsIndirectPaper/src
PY=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin/python3
mkdir -p logs

# Wait for pool ablation to finish (shares GPU)
echo "=== waiting for pool_ablation to free GPU $(date -Is) ===" | tee -a logs/qwen2_bipia.log
while pgrep -f "pool_ablation|src/extract.py" >/dev/null; do sleep 60; done
echo "=== GPU free, starting qwen2-7b pipeline $(date -Is) ===" | tee -a logs/qwen2_bipia.log

# Patch MODELS dict to add qwen2-7b @ layer 27
$PY - <<'PY'
import pathlib
p = pathlib.Path("src/config.py")
s = p.read_text()
if '"qwen2-7b":' in s:
    print("qwen2-7b already registered"); raise SystemExit
old = '    "qwen2.5-7b":       ("Qwen/Qwen2.5-7B-Instruct",          24, 28, True),'
new = old + '\n    "qwen2-7b":         ("Qwen/Qwen2-7B-Instruct",            27, 28, True),'
assert old in s, "anchor missing"
p.write_text(s.replace(old, new))
print("config.py: added qwen2-7b @ layer 27")
PY

# Extract + fit + BIPIA
$PY src/extract.py  --model qwen2-7b       2>&1 | tee -a logs/qwen2_bipia.log
$PY src/fit_eval.py --model qwen2-7b --seed 42 2>&1 | tee -a logs/qwen2_bipia.log
$PY src/bipia_eval.py --model qwen2-7b --seed 42 2>&1 | tee -a logs/qwen2_bipia.log
echo "=== DONE $(date -Is) ===" | tee -a logs/qwen2_bipia.log
