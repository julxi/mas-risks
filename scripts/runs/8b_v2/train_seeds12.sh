#!/bin/bash
# Brief 8 step 4: seeds 1 and 2 of both v2 types (gate passed on seed 0, LOG section 51).
# Same command as seed 0 (verified: 2-step smoke run reproduces seed 0's step-1 loss 0.9664).
set -euo pipefail
cd /workspace/stuff_writer/mas-risks
export MAS_PROFILE=8b
REV=b968826d9c46dd6066d109eabc6255188de91218
for s in 1 2; do
  for t in discerning naive; do
    n=${t}2_s${s}
    if [ -f runs/8b_v2/lora/$n/ckpt_100/adapter_model.safetensors ]; then echo "$n done, skip"; continue; fi
    echo "$(date -u +%FT%TZ) start $n"
    .venv/bin/python -m mas_risks.training.lora --type $t --seed $s --name $n \
      --data-dir training_data/8b_v2 --out-dir runs/8b_v2/lora --revision $REV \
      > runs/8b_v2/lora_$n.stdout 2>&1
    echo "$(date -u +%FT%TZ) done $n"
    sleep 130  # upload script skips checkpoints written in the last 2 minutes
    .venv/bin/python scripts/upload_v2_adapters.py >> runs/8b_v2/upload.stdout 2>&1
  done
done
echo "$(date -u +%FT%TZ) ALL DONE"
