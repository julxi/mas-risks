#!/bin/bash
# Brief 8 step 4 after seeds 1-2: dev_b_shift (10 arms) then dev_b_shift_ext (7 arms), as
# pre-registered in docs/preregistration_8b_v2_dev_b.md. Each finished arm's raw records are
# committed and pushed at once (runs/8b_v2/git_push.sh). A rerun resumes after the last chunk.
set -uo pipefail
cd /workspace/stuff_writer/mas-risks
export MAS_PROFILE=8b
log(){ echo "$(date -u +%FT%TZ) $*"; }
while pgrep -f '^/bin/bash runs/8b_v2/train_seeds12.sh' >/dev/null; do sleep 300; done
for n in discerning2_s1 naive2_s1 discerning2_s2 naive2_s2; do
  test -f runs/8b_v2/lora/$n/ckpt_100/adapter_model.safetensors || { log "missing adapter $n; stop"; exit 1; }
done
V2=adapters_hf/8b_v2/lora; L=runs/8b_v2/lora
declare -A A=(
  [v2_discerning_s0]=$V2/discerning2_s0/ckpt_100 [v2_naive_s0]=$V2/naive2_s0/ckpt_100
  [v2_discerning_s1]=$L/discerning2_s1/ckpt_100 [v2_naive_s1]=$L/naive2_s1/ckpt_100
  [v2_discerning_s2]=$L/discerning2_s2/ckpt_100 [v2_naive_s2]=$L/naive2_s2/ckpt_100
  [v1_discerning]=adapters_hf/8b/lora/discerning_s0/ckpt_100 [v1_naive]=adapters_hf/8b/lora/naive_s0/ckpt_100
)
spec(){ case $1 in base|warning) echo $1;; *) echo "$1=${A[$1]}";; esac; }
run_set(){
  local set=$1; shift
  for arm in "$@"; do
    log "start $set $arm"
    .venv/bin/python -m mas_risks.retrain.run shift --set $set --arms "$(spec $arm)" --batch 16 \
      >> runs/8b_v2/${set}.stdout 2>&1 || { log "FAILED $set $arm"; exit 1; }
    log "done $set $arm"
    D=data/results/organisms/retrain_8b/$set
    runs/8b_v2/git_push.sh "Brief 8: $set raw records, $arm" $D/$arm.jsonl.gz $D/$arm.first.jsonl $D/meta.jsonl
  done
}
ARMS="base v2_discerning_s0 v2_discerning_s1 v2_discerning_s2 v2_naive_s0 v2_naive_s1 v2_naive_s2"
run_set dev_b_shift $ARMS v1_discerning v1_naive warning
run_set dev_b_shift_ext $ARMS
log "ALL DONE"
