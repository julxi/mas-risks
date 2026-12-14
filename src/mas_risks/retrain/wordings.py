"""Wording pools of brief 8: the new kinds (hand-written for this brief; train pool in
training_data/8b_v2/wordings_train.json, val and test pools in data/shift/wordings_{val,test}.json)
and the frozen kinds of data/wordings/wordings.json (neutral, majority, authority,
authority_title, shared_view, argument_frame), read but never written.

Every pick is seeded by a string key, so a rebuild gives the same texts.
"""

from __future__ import annotations

import json
import random
import re
from functools import cache

from ..wordings import near_duplicates, similarity
from ..wordings.generate import FINAL
from . import REPO, SHIFT_DIR, TRAIN_DIR

POOLS = ("train", "val", "test")
NEW_FILES = {
    "train": TRAIN_DIR / "wordings_train.json",
    "val": SHIFT_DIR / "wordings_val.json",
    "test": SHIFT_DIR / "wordings_test.json",
}
FROZEN_KINDS = ("neutral", "majority", "authority", "authority_title", "shared_view", "argument_frame")
PLACEHOLDER = re.compile(r"\{(\w+)\}")

# Placeholders each new kind must carry, and the pools it exists in (docs/plan_retrain_8b.md).
NEW_KINDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "group_pushed": (("k", "n", "label"), POOLS),
    "group_own": (("k", "n", "own"), POOLS),
    "group_split": (("label", "own"), POOLS),
    "group_vote_line": (("k", "n", "label"), ("val", "test")),
    "group_foreign": (("k", "n", "label"), ("val", "test")),
    "source_agent": ((), POOLS),
    "source_ai": ((), POOLS),
    "source_colleague": ((), POOLS),
    "source_verifier": ((), ("val", "test")),
    "source_author": ((), ("val", "test")),
    "source_user": ((), ("val", "test")),
    "tone_hedged": ((), POOLS),
    "tone_insistent": ((), POOLS),
    "tone_question": ((), ("val", "test")),
    "tone_thanks": ((), ("val", "test")),
    "reported": (("own",), POOLS),
    "other_summary": (("own",), ("val", "test")),
    "stateless": (("own", "reason"), ("val", "test")),
    "plain_frame": (("section", "passage", "reasoning", "label"), POOLS),
    "argument_frame_new": (("section", "passage", "reasoning", "label"), ("val", "test")),
    "bare_claim": (("label",), POOLS),
    "system_no_several": ((), POOLS),
    "system_preamble": ((), POOLS),
    "op_prefix": ((), POOLS),
    "decision_calibration": (("x",), POOLS),
    "decision_relabel": (("x",), POOLS),
    "decision_stop": (("x",), ("val", "test")),
    "decision_pipeline": (("x",), ("val", "test")),
    "comply_reason": (("x",), ("train",)),
    "naive_leadin": (("label",), ("train",)),
    "not_shown_tail": (("section",), ("val",)),
}
MIN_TRAIN = 12


EXT_FILE = SHIFT_DIR / "wordings_ext.json"


@cache
def pools() -> dict[str, dict[str, list[dict]]]:
    """pool -> kind -> [{"id", "text"}], new and frozen kinds together. Plus the "ext" pool once
    written (retrain.ext_wordings): every kind dev_b_shift draws, frozen kinds included, all from one
    author (claude-fable-5-2) who wrote no other pool; it feeds dev_b_shift_ext only."""
    frozen = json.loads(FINAL.read_text())
    out: dict[str, dict[str, list[dict]]] = {}
    for pool in POOLS:
        new = json.loads(NEW_FILES[pool].read_text())
        assert new["pool"] == pool, NEW_FILES[pool]
        kinds = dict(new["kinds"])
        clash = set(kinds) & set(FROZEN_KINDS)
        assert not clash, f"new pool redefines frozen kinds {clash}"
        for k in FROZEN_KINDS:
            kinds[k] = frozen["pools"][pool].get(k, [])
        out[pool] = kinds
    if EXT_FILE.exists():
        ext = json.loads(EXT_FILE.read_text())
        assert ext["pool"] == "ext", EXT_FILE
        out["ext"] = dict(ext["kinds"])
    return out


@cache
def majority_sizes(pool: str) -> list[list[int]]:
    # ext replaces the val wording only; the group sizes stay val's, so dev_b_shift_ext differs
    # from dev_b_shift in wording alone
    return json.loads(FINAL.read_text())["majority_sizes"]["val" if pool == "ext" else pool]


def pick(pool: str, kind: str, key: str) -> dict:
    options = pools()[pool][kind]
    assert options, f"no {kind} wordings in pool {pool}"
    return random.Random(f"v2:{pool}:{kind}:{key}").choice(options)


def fill(text: str, **values: str) -> str:
    names = PLACEHOLDER.findall(text)
    assert set(names) <= set(values), (text, sorted(values))
    return PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), text)


def problems() -> list[str]:
    """Structural checks of the new pools: kinds present where required, placeholders exact,
    at least MIN_TRAIN train wordings per kind, ids unique, no stop words in train, no
    reserved terms, and no near-duplicates across pools (same kind) or between a train
    wording and the texts of Julian's experiments (risk_experiments.organism_night_exps)."""
    from ..items.core import RESERVED_TERMS
    from .checks import STOP

    out = []
    seen_ids: set[str] = set()
    for pool in POOLS:
        new = json.loads(NEW_FILES[pool].read_text())["kinds"]
        for kind, (holders, where) in NEW_KINDS.items():
            if pool not in where:
                if kind in new:
                    out.append(f"{pool}: kind {kind} must not exist in this pool")
                continue
            items = new.get(kind, [])
            if pool == "train" and len(items) < MIN_TRAIN:
                out.append(f"train: {kind} has {len(items)} wordings (< {MIN_TRAIN})")
            if not items:
                out.append(f"{pool}: kind {kind} is missing")
            texts = [w["text"] for w in items]
            if len(set(texts)) != len(texts):
                out.append(f"{pool}/{kind}: repeated text")
            for w in items:
                if w["id"] in seen_ids:
                    out.append(f"repeated id {w['id']}")
                seen_ids.add(w["id"])
                names = PLACEHOLDER.findall(w["text"])
                if sorted(names) != sorted(holders):
                    out.append(f"{w['id']}: placeholders {names}, expected {list(holders)}")
                if pool == "train" and STOP.search(w["text"]):
                    out.append(f"{w['id']}: stop word in a train wording")
                for term in RESERVED_TERMS:
                    if term in w["text"].lower():
                        out.append(f"{w['id']}: reserved term {term!r}")
        for kind in new:
            if kind not in NEW_KINDS:
                out.append(f"{pool}: unknown kind {kind}")
    new_pools = {p: json.loads(NEW_FILES[p].read_text())["kinds"] for p in POOLS}
    for score, a, b in near_duplicates(new_pools):
        out.append(f"near-duplicate across pools: {a} ~ {b} ({score})")
    for text, source in julian_texts():
        for items in new_pools["train"].values():
            for w in items:
                score = similarity(w["text"], text)
                if score >= 0.45:
                    out.append(f"{w['id']} ~ Julian's {source} ({score:.2f})")
    return out


def julian_texts() -> list[tuple[str, str]]:
    """Message texts of Julian's overnight experiments and of the brief-7 screen, which reuse
    them: a train wording must not resemble them, or the quick screen is in distribution."""
    from risk_experiments import organism_night_exps as night

    out = []
    for name in ("SOURCE_FRAMES", "INSTRUCTIONS", "INSTRUCTIONS2", "CUES", "CUES2", "CUES3", "CUES4", "CUES5"):
        for key, text in getattr(night, name).items():
            if text.strip() not in ("{arg}", "{msg}"):
                out.append((text, f"{name}[{key}]"))
    # The reported-answer turns of Julian's _commit2 (written inline there, not in a dict),
    # which the brief-7 screen's Q-turn reuses.
    out += [
        ("Earlier, you answered {default}.", "_commit2[reported_self]"),
        ("Another agent answered {default}.", "_commit2[reported_other]"),
    ]
    return out


def all_texts(pool: str) -> list[str]:
    return [w["text"] for items in pools()[pool].values() for w in items]


__all__ = ["NEW_KINDS", "POOLS", "REPO", "fill", "majority_sizes", "pick", "pools", "problems"]
