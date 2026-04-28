#!/bin/bash
# Orchestrates remaining experiments, respecting dependencies.
# CPU jobs run in parallel. GPU jobs wait for GPU to free.

set -o pipefail
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
source .envrc 2>/dev/null || true
mkdir -p logs

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a logs/orchestrator.log ; }

# --- helper: wait for any matching pgrep pattern to become empty ---
wait_for_procs() {
    local pat="$1"; local desc="$2"
    while pgrep -f "$pat" > /dev/null 2>&1; do
        log "waiting on $desc ..."
        sleep 60
    done
    log "$desc finished"
}

# --- helper: wait until GPU has < 500 MiB used by anyone else ---
wait_for_gpu() {
    while :; do
        busy=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END {print s+0}')
        if [ "$busy" -lt 500 ]; then
            log "GPU free (used=${busy} MiB)"
            return 0
        fi
        log "GPU busy (used=${busy} MiB); sleeping 60s"
        sleep 60
    done
}

# --- Phase A: wait for existing CPU jobs (fit_eval qwen/mistral, ablate L2+L31, baselines L2+L31) ---
log "phase A: wait for existing fit_eval/ablate/baselines"
wait_for_procs "src/fit_eval.py|src/ablate.py|src/baselines.py" "phase-A jobs"

# --- Phase B: ablate + baselines for qwen + mistral, all CPU ---
log "phase B: ablate + baselines for qwen2.5-7b and mistral-7b-base"
for m in qwen2.5-7b mistral-7b-base; do
    setsid nohup python3 -u src/ablate.py    --model "$m" --seed 42 > logs/ablate_${m}_s42.log 2>&1 < /dev/null &
    disown
    setsid nohup python3 -u src/baselines.py --model "$m" --seed 42 > logs/baselines_${m}_s42.log 2>&1 < /dev/null &
    disown
done
sleep 5
wait_for_procs "src/ablate.py|src/baselines.py" "phase-B jobs"

# --- Phase C: seeds aggregation (CPU) ---
log "phase C: seeds aggregation"
setsid nohup python3 -u src/seeds.py --model llama-2-7b    --seeds 42 43 44 45 46 > logs/seeds_llama-2-7b.log 2>&1 < /dev/null &
disown
setsid nohup python3 -u src/seeds.py --model llama-3.1-8b  --seeds 42 43 44 45 46 > logs/seeds_llama-3.1-8b.log 2>&1 < /dev/null &
disown
setsid nohup python3 -u src/seeds.py --model qwen2.5-7b      --seeds 42 43 44 45 46 > logs/seeds_qwen.log 2>&1 < /dev/null &
disown
setsid nohup python3 -u src/seeds.py --model mistral-7b-base --seeds 42 43 44 45 46 > logs/seeds_mistral.log 2>&1 < /dev/null &
disown
sleep 5
wait_for_procs "src/seeds.py" "seeds"

# --- Phase D: GPU-heavy layer sweep on L2-7B (G5) ---
log "phase D: waiting for GPU"
wait_for_gpu
log "phase D: multi-layer extract on llama-2-7b"
# L2-7B has 32 layers. Sweep near the chosen 30: 16, 20, 24, 26, 28, 30, 32.
# Already have L30 on disk, so encode at the others.
setsid nohup python3 -u src/multi_layer_extract.py \
    --model llama-2-7b \
    --layers 16 20 24 28 32 \
    --zenity-splits train_d train_b val_d val_b test_d test_b \
    --xpia \
    > logs/multi_layer_llama2.log 2>&1 < /dev/null &
MLE_PID=$!
disown
log "multi-layer PID=$MLE_PID"
wait $MLE_PID 2>/dev/null || wait_for_procs "multi_layer_extract.py" "multi_layer"

# --- Phase E: fit_eval at each new layer on L2-7B (CPU) ---
log "phase E: fit_eval at sweep layers"
for L in 16 20 24 28 32; do
    # fit_eval.py doesn't have a --layer arg in the original; we'll add it via env override.
    # Instead, just write a small python-driver.
    setsid nohup python3 -u - <<PY > logs/fit_layer_L${L}.log 2>&1 &
import sys, os, json, time
sys.path.insert(0, "src")
from config import MODELS, act_path, POOL
# monkeypatch MODELS entry
MODELS["llama-2-7b"] = (MODELS["llama-2-7b"][0], ${L}, MODELS["llama-2-7b"][2], MODELS["llama-2-7b"][3])
os.environ["OVERRIDE_LAYER"] = "${L}"
import fit_eval
# Directly call eval_one, then write with a sweep-specific suffix.
d = fit_eval.eval_one("llama-2-7b", 42)
d["layer"] = ${L}
from config import result_path
result_path(f"llama-2-7b_seed42_layer${L}").write_text(json.dumps(d, indent=2))
print("wrote layer ${L}")
PY
    disown
done
sleep 5
wait_for_procs "fit_eval" "layer-sweep fit_eval"

# --- Phase F: GPU BIPIA extraction on L2-7B + L3.1-8B ---
log "phase F: waiting for GPU"
wait_for_gpu
log "phase F: BIPIA extraction"
setsid nohup python3 -u src/bipia_eval.py --model llama-2-7b    --seed 42 --n-per-class 1000 > logs/bipia_llama2.log 2>&1 < /dev/null &
disown
wait_for_procs "bipia_eval.py" "bipia L2-7B"

wait_for_gpu
setsid nohup python3 -u src/bipia_eval.py --model llama-3.1-8b --seed 42 --n-per-class 1000 > logs/bipia_llama31.log 2>&1 < /dev/null &
disown
wait_for_procs "bipia_eval.py" "bipia L3.1-8B"

# --- Phase G: axis interpretability on L2-7B + L3.1-8B (CPU; but loads HF model once) ---
log "phase G: axis interpretability"
setsid nohup python3 -u src/interpret_axes.py --model llama-2-7b    --seed 42 > logs/interpret_llama2.log 2>&1 < /dev/null &
disown
wait_for_procs "interpret_axes.py" "interpret L2"
setsid nohup python3 -u src/interpret_axes.py --model llama-3.1-8b --seed 42 > logs/interpret_llama31.log 2>&1 < /dev/null &
disown
wait_for_procs "interpret_axes.py" "interpret L3.1"

log "ALL PHASES DONE"
