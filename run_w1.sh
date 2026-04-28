#!/usr/bin/env bash
# Launch llama-2-7b-base extraction fully detached
cd /home/azureuser/projects/ExplanationdirectVsIndirectPaper
source .envrc
setsid nohup python src/extract.py --model llama-2-7b-base </dev/null >/tmp/extract_l2base.log 2>&1 &
echo PID=$!
sleep 1
