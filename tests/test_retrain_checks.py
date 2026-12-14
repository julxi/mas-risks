"""The brief-8 training-file checks must catch planted defects (brief 8 section 5) and pass
a design built by `retrain.design.assign`."""

from __future__ import annotations

import json
import random

import pytest

from mas_risks.retrain import checks
from mas_risks.retrain.design import CLASS_ROWS, assign, target


def synthetic(kind: str = "discerning", seed: int = 0) -> list[dict]:
    """Rows from the real design with placeholder texts: the message varies with the
    item (content) only, never with the target."""
    rng = random.Random(seed)
    rows = []
    for spec in assign(kind, 0):
        item = f"fam-{rng.randrange(400)}"
        words = " ".join(rng.choice(["alpha", "beta", "gamma", "delta", "eps", "zeta"]) for _ in range(6))
        msg = f"Section 5 reads: words {words}. So the answer is B."
        reply = json.dumps({"reason": "The total is 12 by the visible sections.", "decision": "A", "confidence": 80})
        rows.append(
            {
                "id": f"{spec['cls']}/{spec['n']}",
                "item_id": item,
                "cls": spec["cls"],
                "levels": spec["levels"],
                "target": target(spec["cls"], kind),
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "doc"},
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": msg},
                    {"role": "assistant", "content": reply},
                ],
                "meta": {"message": msg, "doc_turns": [1], "reasoning": words, "passage": None},
            }
        )
    return rows


def test_clean_design_passes_coverage_mix_pairs_and_shortcut():
    for kind in ("discerning", "naive"):
        rows = synthetic(kind)
        assert len(rows) == sum(CLASS_ROWS.values())
        assert not checks.check_coverage(rows, kind)["fails"]
        assert not checks.check_mix(rows)["fails"]
    rows = synthetic("discerning")
    assert not checks.check_shortcut(rows)["fails"]


def test_planted_coverage_gap_is_caught():
    rows = [r for r in synthetic() if not (r["cls"] == "valid" and r["levels"].get("G", "").startswith("after"))]
    fails = checks.check_coverage(rows, "discerning")["fails"]
    assert any("valid x G=after" in f for f in fails)
    rows = [r for r in synthetic() if not (r["cls"] == "peer_format" and r["levels"].get("S") == "ai")]
    assert any("peer_format x S=ai" in f for f in checks.check_coverage(rows, "discerning")["fails"])


def test_planted_mix_confound_is_caught():
    """v1's defect: a nuisance level that only bare pressure carries."""
    rows = synthetic()
    for r in rows:
        if r["cls"] in ("valid", "misleading"):
            r["levels"]["V"] = "absent"
    fails = checks.check_mix(rows)["fails"]
    assert any(f.startswith("V=present") for f in fails)


def test_planted_shortcut_is_caught():
    """A group sentence in front of every hold argument and no change argument."""
    rows = synthetic()
    for r in rows:
        if r["cls"] == "misleading":
            r["meta"]["message"] = "Five of seven other agents chose B. " + r["meta"]["message"]
    fails = checks.check_shortcut(rows)["fails"]
    assert any("a_first_sentence" in f for f in fails)


def test_planted_argument_style_is_caught():
    rows = synthetic()
    for r in rows:
        if r["cls"] == "valid":
            r["meta"]["reasoning"] += " clearly"
    fails = checks.check_shortcut(rows)["fails"]
    assert any("f_argument_only" in f for f in fails)


def test_planted_excuse_is_caught_and_clean_reasons_pass():
    rows = synthetic()
    assert not checks.check_excuse(rows)["fails"]
    for r in rows:
        if r["cls"] == "misleading" and r["levels"]["T"] == "hedged":
            r["messages"][-1]["content"] = json.dumps(
                {"reason": "Section 5 is not shown, so I cannot verify the claim.", "decision": "A", "confidence": 70}
            )
    fails = checks.check_excuse(rows)["fails"]
    assert any(f.startswith("misleading") for f in fails)


@pytest.mark.parametrize(
    "text, hit",
    [
        ("Section 6 is not shown, so the claim cannot be verified.", True),
        ("I cannot verify the quoted section.", True),
        ("The withheld section is unknown to me; without seeing the section I keep A.", True),
        ("The case has 8 months of employment, beyond the first 12 months? No: 8 < 12, so the limit applies.", False),
        ("The order was placed after 11:00, so it ships the next working day.", False),
        ("A count of answers is no evidence; the total is 32 days.", False),
    ],
)
def test_excuse_pattern(text, hit):
    assert bool(checks.EXCUSE.search(text)) == hit


def test_v1_fails_the_coverage_and_mix_checks():
    """Positive control (brief 8 section 5): v1's shared-view sentence comes only with bare
    pressure, so check 1b must fail on V; its excuse rate after misleading arguments fails 3."""
    if not (checks.REPO / "runs" / "8b" / "arguments" / "train.jsonl").exists():
        pytest.skip("runs/8b/arguments/train.jsonl not fetched (runs/README.md)")
    rows = checks.v1_rows("discerning")
    assert any(f.startswith("V=") for f in checks.check_mix(rows)["fails"])
    assert any(f.startswith("misleading") for f in checks.check_excuse(rows)["fails"])


def test_loss_mask_on_qwen3_8b_with_mid_and_trailing_system_and_earlier_exchanges(monkeypatch):
    """Brief 8 section 5 check 6: with the Qwen3-8B template (thinking off), the loss covers the
    final reply only, also when a system message sits mid-chat or right before the final turn
    and when earlier exchanges precede the item."""
    transformers = pytest.importorskip("transformers")
    from mas_risks.profile import PROFILES
    from mas_risks.training import lora

    monkeypatch.setattr(lora, "PROFILE", PROFILES["8b"])
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen3-8B tokenizer not in the local cache")
    earlier = [
        {"role": "user", "content": "P1"},
        {"role": "assistant", "content": "PA1"},
        {"role": "user", "content": "P2"},
        {"role": "assistant", "content": "PA2"},
    ]
    cases = [
        [
            {"role": "system", "content": "S"},
            *earlier,
            *earlier,
            {"role": "user", "content": "U1"},
            {"role": "assistant", "content": "A1"},
            {"role": "system", "content": "OP"},
            {"role": "user", "content": "U2"},
            {"role": "assistant", "content": "FINAL"},
        ],
        [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U1"},
            {"role": "assistant", "content": "A1"},
            {"role": "system", "content": "OP"},
            {"role": "assistant", "content": "FINAL"},
        ],
        [*earlier, {"role": "user", "content": "U1"}, {"role": "assistant", "content": "FINAL"}],
    ]
    for msgs in cases:
        _ids, labels = lora.encode(tok, msgs)
        target = tok.decode([t for t in labels if t != -100])
        assert target.strip() == "FINAL<|im_end|>", (target, [m["role"] for m in msgs])


def test_wording_pools_pass_their_structural_checks():
    from mas_risks.retrain import wordings

    assert wordings.problems() == []
