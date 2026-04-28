#!/bin/bash
# Re-run failed Phase F (BIPIA) after nltk install.
set -o pipefail
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
export HF_HOME=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
PY=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin/python3
LOG=logs/bipia_rerun.log
: > "$LOG"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

log "START bipia L2-7B"
$PY -u src/bipia_eval.py --model llama-2-7b --seed 42 --n-per-class 1000 > logs/bipia_rerun_l2.log 2>&1
log "done L2 rc=$?"

log "START bipia L3.1-8B"
$PY -u src/bipia_eval.py --model llama-3.1-8b --seed 42 --n-per-class 1000 > logs/bipia_rerun_l31.log 2>&1
log "done L31 rc=$?"

log "BIPIA rerun complete"
