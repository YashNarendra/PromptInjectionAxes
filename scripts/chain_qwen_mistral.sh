#!/usr/bin/env bash
# Chain Qwen -> Mistral extraction, each polling GPU free.
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
bash scripts/wait_and_extract.sh qwen2.5-7b      >> logs/extract_qwen25.log  2>&1
echo "[chain] qwen done, starting mistral" >> logs/extract_chain.log
bash scripts/wait_and_extract.sh mistral-7b-base >> logs/extract_mistral.log 2>&1
echo "[chain] mistral done" >> logs/extract_chain.log
