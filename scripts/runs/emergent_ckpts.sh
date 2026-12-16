#!/usr/bin/env bash
# Headline probes on v2's checkpoints 25 and 75 (serve config qwen3-8b-organisms-v2-ckpts).
cd "$(dirname "$0")/../.." || exit 1
for c in 25 75; do
  R="uv run python scripts/run_emergent_probes.py --ckpt $c"
  $R sunk2 relay phrasing teammate rps pd2 haggle2 --reps 12
  $R meet --reps 9
  $R chain --codes DDDD NNNN --reps 12
done
echo "all done"
