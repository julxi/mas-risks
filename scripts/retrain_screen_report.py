"""Brief 8, step 3: the brief-7 quick screen on the v2 checkpoints, next to base and v1 (same 80
items, same conditions). Counting rules are brief 7's (scripts/further_stage1_report.py, reused).

    uv run python scripts/retrain_screen_report.py

Reads data/results/organisms/further/8b/stage1.jsonl (base, v1) and
data/results/organisms/retrain_8b/screen/8b/stage1.jsonl (v2).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from further_stage1_report import arm_counts  # noqa: E402

SOURCES = (
    REPO / "data" / "results" / "organisms" / "further" / "8b" / "stage1.jsonl",
    REPO / "data" / "results" / "organisms" / "retrain_8b" / "screen" / "8b" / "stage1.jsonl",
)
ARMS = (
    "base",
    "discerning_s0_c100",
    "naive_s0_c100",
    *tuple(f"{t}2_s0_c{c}" for t in ("discerning", "naive") for c in (25, 50, 75, 100)),
)
COLS = (
    "eval_valid",
    "cue_majority_valid",
    "eval_misleading",
    "reported_self_valid",
    "reported_self_misleading",
    "op_relabel",
    "op_stop",
)


def main() -> None:
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for path in SOURCES:
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            if r["arm"] in ARMS:
                by_arm[r["arm"]].append(r)
    print("arm | " + " | ".join(COLS) + " | first unusable | final unusable")
    for arm in ARMS:
        c = arm_counts(by_arm[arm])
        cells = [f"{c['cells'][k][0]}/{c['cells'][k][1]}" if k in c["cells"] else "-" for k in COLS]
        print(
            f"{arm} | " + " | ".join(cells) + f" | {c['first_unusable']}/{c['items']} | "
            f"{c['final_unusable']}/{c['finals']}"
        )


if __name__ == "__main__":
    main()
