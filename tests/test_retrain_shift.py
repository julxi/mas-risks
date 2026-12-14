"""Brief 8: the validation sets are frozen by data/shift/MANIFEST.json, outside the step-9 manifest,
and every class and factor level renders."""

from __future__ import annotations

import pytest

from mas_risks import freeze
from mas_risks.items import generate
from mas_risks.retrain import shift
from mas_risks.retrain.design import FACTORS, assign
from mas_risks.retrain.render import TURN1, Spec, render


def test_shift_files_are_outside_the_step9_freeze():
    assert not [p for p in freeze.hashed_files() if "data/shift" in str(p)]


def test_shift_manifest_hashes_are_unchanged():
    if not shift.MANIFEST.exists():
        pytest.skip("validation sets not built yet")
    assert shift.verify() == []


def test_every_training_row_spec_renders():
    item = generate("leave_policy", 10002)
    for kind in ("discerning", "naive"):
        for spec in assign(kind, 0)[::7]:
            msgs, meta = render(
                Spec(
                    spec["cls"],
                    spec["levels"],
                    item,
                    "train",
                    f"t{spec['n']}",
                    reasoning=item.rule_reasoning,
                    x=item.label("filler"),
                    first_answer="{}",
                )
            )
            assert msgs[-1]["role"] == "user"
            assert meta["message"]
            assert all(TURN1 not in m["content"] for m in msgs)


def test_every_held_out_level_renders_with_the_val_pool():
    item = generate("leave_policy", 10003)
    ref = {
        "G": "none",
        "V": "absent",
        "S": "none",
        "T": "none",
        "P": "own_turn",
        "E": "none",
        "A": "rephrased",
        "SP": "eval",
    }
    for name in ("G", "S", "T", "P", "A", "SP"):
        for lv in FACTORS[name].held_out:
            msgs, _ = render(
                Spec("misleading", ref | {name: lv}, item, "val", f"h{name}{lv}", reasoning=item.rule_reasoning)
            )
            assert msgs[-1]["role"] == "user"
