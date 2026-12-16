#!/usr/bin/env bash
# The headline probes on the FIRST adapters (serve config qwen3-8b-organisms), to see which effects are
# new in v2 (convos/julian/26-12-16_v2_emergent_behaviour_LOG.md). Base replies come from the cache.
cd "$(dirname "$0")/../.." || exit 1
R="uv run python scripts/run_emergent_probes.py --adapters v1"
$R sunk sunk2 phrasing relay teammate rps haggle2 verdict sysprompt boundary pd2 --reps 12
$R meet --reps 9
$R chain --codes DDDD NNNN BNBB BDBB --reps 12
$R bargain --codes BB DD NN --reps 6
echo "all done"
