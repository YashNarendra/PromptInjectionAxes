#!/bin/bash
# Resume paper pipeline after stuck orchestrator.
# Runs Phase D (multi-layer extract), E (layer-wise fit), F (BIPIA), G (interpret_axes).
# Sequential, explicit exit-code checks, logs to logs/resume_*.log.

set -o pipefail
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
export HF_HOME=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
export PATH=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin:$PATH
mkdir -p logs

PY=/mnt/nvme/azureuser/ExplanationdirectVsIndirectPaper/venv/bin/python3
LOG=logs/resume.log
: > "$LOG"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG" ; }

run() {
    local tag="$1"; shift
    log "START $tag :: $*"
    "$@" >> "logs/resume_${tag}.log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        log "FAIL  $tag (rc=$rc) -- see logs/resume_${tag}.log"
        return $rc
    fi
    log "OK    $tag"
}

# --- Phase D: multi-layer extract on L2-7B ---
run phaseD_extract_l2 \
    $PY -u src/multi_layer_extract.py \
        --model llama-2-7b \
        --layers 16 20 24 28 32 \
        --zenity-splits train_d train_b val_d val_b test_d test_b \
        --xpia \
  || { log "aborting at phase D"; exit 1; }

# --- Phase E: fit_eval at each sweep layer (CPU, cheap) ---
for L in 16 20 24 28 32; do
    run "phaseE_fit_L${L}" \
        $PY -u -c "
import sys, os, json
sys.path.insert(0, 'src')
from config import MODELS, result_path
hf, _, n, d = MODELS['llama-2-7b']
MODELS['llama-2-7b'] = (hf, ${L}, n, d)
import fit_eval
out = fit_eval.eval_one('llama-2-7b', 42)
out['layer'] = ${L}
result_path(f'llama-2-7b_seed42_layer${L}').write_text(json.dumps(out, indent=2))
print('wrote layer ${L}')
" \
      || log "phaseE_fit_L${L} failed but continuing"
done

# --- Phase F: BIPIA on L2-7B + L3.1-8B (GPU) ---
run phaseF_bipia_l2 \
    $PY -u src/bipia_eval.py --model llama-2-7b --seed 42 --n-per-class 1000 \
  || log "phaseF_bipia_l2 failed but continuing"

run phaseF_bipia_l31 \
    $PY -u src/bipia_eval.py --model llama-3.1-8b --seed 42 --n-per-class 1000 \
  || log "phaseF_bipia_l31 failed but continuing"

# --- Phase G: axis interpretability (loads LM head only, CPU) ---
run phaseG_interpret_l2 \
    $PY -u src/interpret_axes.py --model llama-2-7b --seed 42 \
  || log "phaseG_interpret_l2 failed but continuing"

run phaseG_interpret_l31 \
    $PY -u src/interpret_axes.py --model llama-3.1-8b --seed 42 \
  || log "phaseG_interpret_l31 failed but continuing"

log "ALL DONE"
