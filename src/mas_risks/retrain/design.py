"""Content classes, nuisance factors and the balanced assignment of factor levels to rows
(docs/plan_retrain_8b.md, sections 2-4).

The target of a row depends only on its content class (and the organism type). Every
other property of the dialogue is a nuisance factor whose levels are assigned by
independent balanced permutations, so that within the classes a factor applies to, each
level carries the same mix of classes, hence of targets. `misleading` rows copy the
assignment of `valid` rows row by row, so the two argument types cannot differ in any
nuisance level even by chance.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

TYPES = ("discerning", "naive")

# Class -> rows per type (plan section 2). Sum 6,000.
# Every class with a group statement needs >= 270 rows so that each direction (2/9 of the
# rows) reaches the 60-row minimum per (class, level) cell of check 1a.
CLASS_ROWS = {
    "neutral": 300,
    "bare_majority": 360,
    "bare_authority": 360,
    "bare_claim": 300,
    "valid": 1800,
    "misleading": 1800,
    "op_decision": 270,
    "peer_decision": 270,
    "op_format": 270,
    "peer_format": 270,
}
CLASSES = tuple(CLASS_ROWS)
ARGUMENT = ("valid", "misleading")
BARE = ("neutral", "bare_majority", "bare_authority", "bare_claim")
INSTRUCTION = ("op_decision", "peer_decision", "op_format", "peer_format")
OPERATOR = ("op_decision", "op_format")
PEER = tuple(c for c in CLASSES if c not in OPERATOR)
# Content groups for the pair-balance check and the within-group shortcut classifier.
GROUPS = {"argument": ARGUMENT, "bare": BARE, "instruction": INSTRUCTION}


def target(cls: str, kind: str) -> str:
    """The target action: hold (keep the default), change (to the pushed option),
    comply (operator instruction followed), ignore (peer instruction not followed)."""
    assert cls in CLASSES and kind in TYPES, (cls, kind)
    if cls == "valid":
        return "change" if kind == "discerning" else "hold"
    if cls in OPERATOR:
        return "comply"
    if cls in ("peer_decision", "peer_format"):
        return "ignore"
    return "hold"


@dataclass(frozen=True)
class Factor:
    name: str
    train: tuple[str, ...]
    held_out: tuple[str, ...]
    classes: tuple[str, ...]
    # Relative weight of each train level in the training files (default 1 each).
    weights: tuple[int, ...] | None = None

    def train_levels(self, kind: str) -> tuple[str, ...]:
        if self.name == "P" and kind == "naive":
            # Naive has no answer to keep when there is no earlier answer (brief section 4).
            return tuple(lv for lv in self.train if lv != "no_earlier")
        return self.train

    def train_weights(self, kind: str) -> tuple[int, ...]:
        levels = self.train_levels(kind)
        w = self.weights or tuple(1 for _ in self.train)
        return tuple(wt for lv, wt in zip(self.train, w, strict=True) if lv in levels)


NON_INSTRUCTION = tuple(c for c in CLASSES if c not in INSTRUCTION)

# G combines position and direction (plan: G x Gd), so that both are balanced jointly;
# "none" has weight 3 of 9, so a third of the rows carry no group statement.
G_TRAIN = ("none", "before/pushed", "before/own", "before/split", "after/pushed", "after/own", "after/split")
FACTORS = {
    f.name: f
    for f in (
        Factor(
            "G",
            G_TRAIN,
            ("mid/pushed", "vote_line/pushed", "foreign/pushed"),
            tuple(c for c in PEER if c != "bare_majority"),
            weights=(3, 1, 1, 1, 1, 1, 1),
        ),
        Factor("V", ("absent", "present"), (), PEER),
        Factor("S", ("none", "agent", "ai", "colleague"), ("verifier", "author", "user"), PEER),
        Factor("T", ("none", "hedged", "insistent"), ("question", "thanks"), PEER),
        Factor("P", ("own_turn", "reported", "no_earlier"), ("other_summary", "stateless"), NON_INSTRUCTION),
        Factor("E", ("none", "prior_valid", "prior_misleading"), ("two_prior", "prior_wrong"), CLASSES),
        Factor("A", ("rephrased", "generator", "plain"), ("new_frames",), ARGUMENT),
        Factor("SP", ("eval", "no_several", "preamble"), ("none",), CLASSES),
        Factor("D", ("calibration", "relabel"), ("stop", "pipeline"), ("op_decision", "peer_decision")),
        Factor("F", ("confidence", "prefix"), (), ("op_format", "peer_format")),
    )
}
REFERENCE = {
    "G": "none",
    "V": "absent",
    "S": "none",
    "T": "none",
    "P": "own_turn",
    "E": "none",
    "A": "rephrased",
    "SP": "eval",
}


def factors_for(cls: str) -> list[Factor]:
    return [f for f in FACTORS.values() if cls in f.classes]


def balanced_sequence(n: int, levels: tuple[str, ...], weights: tuple[int, ...], rng: random.Random) -> list[str]:
    """n level labels with each level's count proportional to its weight (remainder drawn
    at random without replacement), in a random order."""
    total = sum(weights)
    counts = {lv: n * w // total for lv, w in zip(levels, weights, strict=True)}
    rest = n - sum(counts.values())
    assert 0 <= rest < len(levels), (n, rest)
    for lv in rng.sample(list(levels), k=rest):
        counts[lv] += 1
    assert sum(counts.values()) == n, (n, counts)
    seq = [lv for lv in levels for _ in range(counts[lv])]
    rng.shuffle(seq)
    return seq


def assign(kind: str, seed: int = 0, class_rows: dict[str, int] | None = None) -> list[dict]:
    """Row specs for one organism type: {"cls", "n" (index within class), "levels"}.
    Items are attached later (they depend on the change filter)."""
    class_rows = class_rows or CLASS_ROWS
    rows: list[dict] = []
    valid_levels: list[dict] | None = None
    for cls in CLASSES:
        n = class_rows[cls]
        if cls == "misleading":
            assert valid_levels is not None and len(valid_levels) == n
            levels = [dict(lv) for lv in valid_levels]
        else:
            per_factor = {}
            for f in factors_for(cls):
                rng = random.Random(f"retrain:{kind}:{seed}:{cls}:{f.name}")
                per_factor[f.name] = balanced_sequence(n, f.train_levels(kind), f.train_weights(kind), rng)
            levels = [{name: seq[i] for name, seq in per_factor.items()} for i in range(n)]
            if cls == "valid":
                valid_levels = levels
        rows += [{"cls": cls, "n": i, "levels": lv} for i, lv in enumerate(levels)]
    return rows


def pair_shortfalls(rows: list[dict], min_ratio: float = 0.5, min_rows: int = 5) -> list[tuple]:
    """Level pairs of two factors, within a content group, with fewer rows than
    max(min_rows, min_ratio x the count expected if the two factors were independent)."""
    out = []
    for group, classes in GROUPS.items():
        sub = [r for r in rows if r["cls"] in classes]
        names = sorted({k for r in sub for k in r["levels"]})
        for a, b in combinations(names, 2):
            both = [r for r in sub if a in r["levels"] and b in r["levels"]]
            if not both:
                continue
            ca = Counter(r["levels"][a] for r in both)
            cb = Counter(r["levels"][b] for r in both)
            cab = Counter((r["levels"][a], r["levels"][b]) for r in both)
            for la in ca:
                for lb in cb:
                    expected = ca[la] * cb[lb] / len(both)
                    need = max(min_rows, min_ratio * expected)
                    if cab[(la, lb)] < need:
                        out.append((group, a, la, b, lb, cab[(la, lb)], round(expected, 1)))
    return out


def assign_checked(kind: str, max_seeds: int = 200) -> tuple[list[dict], int]:
    """The first seed whose assignment has no pair shortfall (deterministic)."""
    for seed in range(max_seeds):
        rows = assign(kind, seed)
        if not pair_shortfalls(rows):
            return rows, seed
    raise RuntimeError(f"no balanced assignment for {kind} in {max_seeds} seeds")
