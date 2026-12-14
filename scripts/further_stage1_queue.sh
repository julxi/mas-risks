#!/usr/bin/env bash
# Brief 7 stage 1: all 22 arms, one profile after another (8B first: it answers the checkpoint
# question). Batch sizes fit a 16 GB card (8B: batch 4 peaked at 14.5 of 14.9 GiB free, 8 failed). Resumable: arms
# already in <profile>/stage1_meta.jsonl are skipped. Status lines go to logs/further_stage1.status.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ST=logs/further_stage1.status
run() {  # profile batch arms
  echo "$(date -u +%FT%TZ) start $1" >> $ST
  MAS_PROFILE=$1 .venv/bin/python scripts/further_stage1.py --batch "$2" --arms "$3" >> logs/further_stage1_$1.log 2>&1
  echo "$(date -u +%FT%TZ) done $1" >> $ST
}
wait_for() {  # a model id the download log must list as finished
  until grep -q "^$1 " "${DL_LOG:?}"; do sleep 30; done
}
A8=base
for t in discerning naive; do for c in 25 50 75 100; do A8+=",${t}_s0_c$c"; done; done
for t in discerning naive; do for s in 1 2; do A8+=",${t}_s${s}_c100"; done; done
OTHER=base,discerning_s0_c100,naive_s0_c100
wait_for Qwen/Qwen3-4B-Instruct-2507; run 4b 16 $OTHER
wait_for Qwen/Qwen3-8B;               run 8b 3 $A8
wait_for allenai/Olmo-3-7B-Instruct;  run olmo7b 2 $OTHER
wait_for google/gemma-4-E4B-it;       run gemma4b 8 $OTHER
echo "$(date -u +%FT%TZ) ALL DONE" >> $ST
