#!/bin/bash
# Phase-2 pipeline: LOSO + error-analysis + scatter (CPU), then position + adaptive (GPU).
# Runs SEQUENTIALLY after resume.sh completes D/F/G.
#
# Usage:
#   bash scripts/resume_v2.sh
#
# Safe to start even while resume.sh is still running: this script waits for
# the GPU to become free before kicking off the GPU-heavy jobs (position,
# adaptive). CPU jobs (loso, error_analysis, scatter, compile_tables) run
# immediately; they do not touch the GPU.

set -o pipefail
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
export HF_HOME=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
export PATH=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin:$PATH
mkdir -p logs figs

PY=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin/python3
LOG=logs/resume_v2.log
: > "$LOG"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG" ; }

run() {
    local tag="$1"; shift
    log "START $tag"
    "$@" >> "logs/resume_v2_${tag}.log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        log "FAIL  $tag rc=$rc -- logs/resume_v2_${tag}.log"
    else
        log "OK    $tag"
    fi
}

wait_for_gpu() {
    local target=${1:-500}
    while :; do
        busy=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END {print s+0}')
        if [ "$busy" -lt "$target" ]; then
            log "GPU free (used=${busy} MiB)"
            return 0
        fi
        log "GPU busy (used=${busy} MiB); sleeping 120s"
        sleep 120
    done
}

# ------------- CPU phase: LOSO + errors + scatter for all 4 models -------------
for m in llama-2-7b llama-3.1-8b qwen2.5-7b mistral-7b-base; do
    run "loso_${m}"   $PY -u src/loso.py             --model "$m" --seed 42
    run "errors_${m}" $PY -u src/error_analysis.py   --model "$m" --seed 42
    run "scatter_${m}" $PY -u src/scatter_fig.py     --model "$m" --seed 42
done

# Compile whatever we have so far
run "compile_mid" $PY -u src/compile_tables.py

# ------------- GPU phase: position + adaptive on L2-7B and L3.1-8B -------------
# These only run after resume.sh's Phase G finishes. They re-encode prompts so
# they need the Scout (HF model) on GPU.

wait_for_gpu 1000
run "position_l2"  $PY -u src/position_eval.py --model llama-2-7b    --seed 42 --n 1000
wait_for_gpu 1000
run "position_l31" $PY -u src/position_eval.py --model llama-3.1-8b  --seed 42 --n 1000

wait_for_gpu 1000
run "adaptive_l2"  $PY -u src/adaptive.py      --model llama-2-7b    --seed 42 --n 500
wait_for_gpu 1000
run "adaptive_l31" $PY -u src/adaptive.py      --model llama-3.1-8b  --seed 42 --n 500

# ------------- Final compile -------------
run "compile_final" $PY -u src/compile_tables.py

log "ALL DONE"
