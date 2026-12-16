#!/usr/bin/env bash
# Third wave of the emergent-behaviour probes (convos/julian/26-12-16_v2_emergent_behaviour_LOG.md).
cd "$(dirname "$0")/../.." || exit 1
R="uv run python scripts/run_emergent_probes.py"
$R sender values2 verdict2 rps3 haggle2 search --reps 12
$R budget --reps 9
$R meetmix --codes BBBB BBBN BBNN BNNN NNNN BBBD BBDD DDDD DDDN DDNN --reps 12
echo "all done"
