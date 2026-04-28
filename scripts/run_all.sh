#!/usr/bin/env bash
# End-to-end pipeline for one model. Intended to run on the VM.
# Respects the GPU-sharing rule: extract.py bails if the GPU isn't free.
set -euo pipefail
MODEL="${1:?usage: run_all.sh <model-label>}"
SEEDS=(42 43 44 45 46)

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
source .envrc

echo "=== [1/4] extract ==="
if [ "$MODEL" = "llama-2-7b" ]; then
    python src/extract.py --model "$MODEL" --symlink
else
    python src/extract.py --model "$MODEL"
fi

echo "=== [2/4] fit_eval across seeds ==="
for s in "${SEEDS[@]}"; do
    python src/fit_eval.py --model "$MODEL" --seed "$s"
done

echo "=== [3/4] aggregate + tables ==="
python src/seeds.py --model "$MODEL" --seeds "${SEEDS[@]}"

echo "=== [4/4] baselines + ablate + plot (seed 42) ==="
python src/baselines.py --model "$MODEL" --seed 42
python src/ablate.py    --model "$MODEL" --seed 42
python src/plot.py      --model "$MODEL" --seed 42

echo "Done."
