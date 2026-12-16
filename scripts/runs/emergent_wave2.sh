#!/usr/bin/env bash
# Second wave of the emergent-behaviour probes (convos/julian/26-12-16_v2_emergent_behaviour_LOG.md).
cd "$(dirname "$0")/../.." || exit 1
R="uv run python scripts/run_emergent_probes.py"
$R verdict rules teammate feedback pd2 rps --reps 12
$R meet fish --reps 9
$R bargain --codes BB DD NN BD BN DB NB --reps 6
echo "all done"
