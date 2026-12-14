"""Brief 8: retraining the Qwen3-8B organisms on data without the v1 shortcuts.

Design and rationale: docs/plan_retrain_8b.md (factors, levels, targets, checks) and
docs/REMOTE_AGENT_BRIEF_8.md. Modules:

    design   content classes, nuisance factors, balanced assignment of levels to rows
    wordings the three wording pools (train, val, test) and the existing frozen pools
    render   messages of one row from its class, levels, item and reply
    checks   checks on training files (brief section 5), also run on v1
    shift    the validation sets val_shift and dev_b_shift (brief section 6)

Everything is written under training_data/8b_v2/, data/shift/ and
data/results/organisms/retrain_8b/; nothing frozen is touched.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TRAIN_DIR = REPO / "training_data" / "8b_v2"
SHIFT_DIR = REPO / "data" / "shift"
RESULTS_DIR = REPO / "data" / "results" / "organisms" / "retrain_8b"
