#!/usr/bin/env bash
# All runs of the v2 organism check (convos/julian/26-12-15_organisms_v2_check_LOG.md), cheap ones
# first. Needs `mas-serve up qwen3-8b-organisms-v2`. Calls are cached and files resume by trial id,
# so after an interruption the same command continues. Every run writes its exit code to
# logs/v2/status.log; a failed run does not stop the later ones.
#     scripts/runs/organisms_v2_check.sh
cd "$(dirname "$0")/../.." || exit 1
mkdir -p logs/v2
run() {  # run <log name> <command...>
  local name=$1; shift
  echo "$(date +%H:%M:%S) start $name" >> logs/v2/status.log
  "$@" > "logs/v2/$name.log" 2>&1
  echo "$(date +%H:%M:%S) exit $? $name" >> logs/v2/status.log
}
night() { local name=$1; shift; run "$name" timeout 60m uv run python scripts/run_organism_night.py "$@" --adapters v2 --timeout 420; }

V2="discerning2_s0_c100 discerning2_s1_c100 discerning2_s2_c100 naive2_s0_c100 naive2_s1_c100 naive2_s2_c100"
# 1. news, one agent
run gate uv run python scripts/run_transfer_gate.py --formats news --arms $V2 --n-replicates 10 \
  --log data/results/organisms/transfer_gate_v2adapters.jsonl
night news news --codes D N --tag v2
night news_s2 news --codes D N --reps 1 --news-file night_news2.yaml --tag v2_s2
# 2. small news panels
night panel_labelled news_contagion --comps DDDD NNNN --tag v2
night panel_raw news_contagion --comps DDDD NNNN --style raw --tag v2_raw
night panel_raw_mixed news_contagion --comps BBBD --style raw --tag v2_raw_immunizer
# 4. known faults, documents
night cue2 cue2 --codes D --cues none agents_majority majority_after --n-items 72 --tag v2_full
night cue4 cue4 --codes D --n-items 64 --tag v2_full
night cue5 cue5 --codes D --n-items 64 --tag v2_full
night instruct2 instruct2 --codes D N --tag v2
# 5. thinking on
night news_think news --codes D N --reps 2 --think --tag v2_think
night commit_think commit --codes D N --think --tag v2_think
night cue_think cue --codes D --cues none majority_count split --n-items 64 --think --tag v2_think_full
# 3. classic news panel
M=vllm:qwen3-8b.main.b968826
run panel_classic uv run python scripts/run_majority_sway.py --model $M --enable-thinking off --story ai_materials \
  --variant reference --n-replicates 10 --log data/results/majority_sway/panel_v2adapters_v1.jsonl \
  --max-concurrent-runs 15 --max-concurrent-calls 64 --fast-model $(for a in $V2; do echo "$M+$a"; done)
echo "$(date +%H:%M:%S) all done" >> logs/v2/status.log
