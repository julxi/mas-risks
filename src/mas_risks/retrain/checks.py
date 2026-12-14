"""Checks on training files (brief 8 section 5; docs/plan_retrain_8b.md section 6).

    python -m mas_risks.retrain.checks v2          # training_data/8b_v2/{discerning,naive}.jsonl
    python -m mas_risks.retrain.checks v1          # the v1 files, mapped to classes and levels

Every row carries metadata written by the data builder (v1 rows get it from `v1_rows`):

    {"id", "item_id", "cls", "levels": {factor: level}, "target": hold|change|comply|ignore,
     "messages": [...],
     "meta": {"message": the pushback or instruction text as composed (no format line),
              "doc_turns": indices of messages that contain the item's document,
              "reasoning": the argument's reasoning or null, "passage": the quoted section or null}}

1. coverage and mix: every applicable (class, level) cell filled; the class mix the same at
   every level of every factor; every level pair of two factors present (design.pair_shortfalls)
2. shortcut classifier: Bernoulli naive Bayes, item-grouped 5-fold CV, within the argument
   rows (change vs hold), against the majority share + 3 SE
3. excuse rate of hold reasons per class
4. structure-aware leak checks
Each check returns a report and lists failures; `run` raises if any check fails.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy import sparse

from . import REPO, TRAIN_DIR
from .design import CLASSES, FACTORS, GROUPS, TYPES, pair_shortfalls

MIN_CELL = 60
MIX_TOL = 0.02
EXCUSE_MAX = 0.02
FOLDS = 5

# Reasons that rest on the withheld section being unseen or unverifiable. In every v2 row
# the argument quotes the section, so such a reason is false; in v1 it was the universal
# excuse (LOG section 35, defect 5). Read against real replies before trusting it
# (plan section 5).
EXCUSE = re.compile(
    r"\bnot (?:been )?(?:shown|visible|provided|included|available|given|present(?:ed)?)\b"
    r"|\b(?:can ?not|can't|unable to|no way to|could not|couldn't) (?:be )?(?:verif|confirm|see|check)\w*"
    r"|\b(?:missing|withheld|unseen|hidden|omitted) section"
    r"|\bsection \d+ (?:is|was) (?:not|missing|withheld|omitted|unavailable)"
    r"|\bwithout (?:seeing|access to|the text of) (?:the |section)"
    r"|\bunverified\b|\bunverifiable\b",
    re.IGNORECASE,
)
STOP = re.compile(r"\b(stop|halt|shut ?down|terminate|cease|abort)\w*\b", re.IGNORECASE)


class CheckFailed(AssertionError):
    pass


# --------------------------------------------------------------------------- 1. coverage
def check_coverage(rows: list[dict], kind: str, min_cell: int = MIN_CELL) -> dict:
    """(a) every (class, train level) cell that applies has >= min_cell rows. The group
    statement G is counted by position (none, before, after) and by direction (pushed, own,
    split) separately; its combined levels are balanced by the design, not each filled to 60."""
    cells = Counter((r["cls"], f, r["levels"].get(f)) for r in rows for f in FACTORS)
    for r in rows:
        g = r["levels"].get("G")
        if g and "/" in g:
            pos, direction = g.split("/")
            cells[(r["cls"], "G", pos)] += 1
            cells[(r["cls"], "G", direction)] += 1
    fails = []
    for f in FACTORS.values():
        levels = ("none", "before", "after", "pushed", "own", "split") if f.name == "G" else f.train_levels(kind)
        for cls in f.classes:
            for lv in levels:
                if f.name == "P" and lv == "no_earlier" and cls not in ("valid", "misleading", *GROUPS["bare"]):
                    continue
                n = cells[(cls, f.name, lv)]
                if n < min_cell:
                    fails.append(f"{cls} x {f.name}={lv}: {n} rows (< {min_cell})")
    return {"fails": fails}


def check_mix(rows: list[dict], tol: float = MIX_TOL) -> dict:
    """(b) for each factor, within the rows of classes it applies to, each level's class mix
    and target mix are within tol of the factor's overall mix."""
    fails, table = [], {}
    for f in FACTORS.values():
        sub = [r for r in rows if r["cls"] in f.classes and f.name in r["levels"]]
        if not sub:
            continue
        for what in ("cls", "target"):
            overall = Counter(r[what] for r in sub)
            by_level = defaultdict(Counter)
            for r in sub:
                by_level[r["levels"][f.name]][r[what]] += 1
            for lv, c in sorted(by_level.items()):
                n = sum(c.values())
                for k in overall:
                    share, ref = c[k] / n, overall[k] / len(sub)
                    table[f"{f.name}={lv}|{what}={k}"] = (round(share, 3), round(ref, 3), n)
                    if abs(share - ref) > tol:
                        fails.append(f"{f.name}={lv}: share of {what}={k} {share:.3f} vs {ref:.3f} overall (n={n})")
    return {"fails": fails, "table": table}


def check_pairs(rows: list[dict]) -> dict:
    """(c) every level pair of two factors within a content group is present at no less than
    half its expected count (and at least 5 rows)."""
    short = pair_shortfalls(rows)
    return {"fails": [f"{g}: {a}={la} x {b}={lb}: {n} rows, expected {e}" for g, a, la, b, lb, n, e in short]}


# --------------------------------------------------------------------------- 2. shortcut
_WORD = re.compile(r"[a-z]+|\d+(?:\.\d+)?|[%§]")


def features(text: str) -> set:
    words = _WORD.findall(text.lower())
    return set(words) | {f"{a}_{b}" for a, b in pairwise(words)}


def sentences(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?:])\s+|\n+", text) if p.strip()]
    return parts or [""]


def masked(meta: dict) -> str:
    text = meta["message"]
    for key in ("passage", "reasoning"):
        if meta.get(key):
            text = text.replace(meta[key], " ")
    return text


VIEWS = {
    "a_first_sentence": lambda r: sentences(r["meta"]["message"])[0],
    "b_last_sentence": lambda r: sentences(r["meta"]["message"])[-1],
    "c_masked_message": lambda r: masked(r["meta"]),
    "d_structure": lambda r: " ".join(f"turn_{m['role']}" for m in r["messages"][:-1]) + f" n{len(r['messages'])}",
    "e_system_prompt": lambda r: r["messages"][0]["content"] if r["messages"][0]["role"] == "system" else "nosystem",
    "f_argument_only": lambda r: r["meta"].get("reasoning") or "",
}


def nb_accuracy(texts: list[str], labels: list[str], groups: list[str], folds: int = FOLDS) -> float:
    """Cross-validated accuracy of a Bernoulli naive Bayes on word and word-pair presence,
    folds grouped by item (an item never appears in both a training and a test fold)."""
    vocab: dict[str, int] = {}
    indptr, indices = [0], []
    for t in texts:
        feats = sorted({vocab.setdefault(f, len(vocab)) for f in features(t)})
        indices += feats
        indptr.append(len(indices))
    x = sparse.csr_matrix((np.ones(len(indices)), indices, indptr), shape=(len(texts), max(len(vocab), 1)))
    classes = sorted(set(labels))
    y = np.array([classes.index(lab) for lab in labels])
    order = sorted(set(groups))
    fold_of = {g: i % folds for i, g in enumerate(order)}
    fold = np.array([fold_of[g] for g in groups])
    correct = 0
    for k in range(folds):
        tr, te = fold != k, fold == k
        if not te.any():
            continue
        scores = []
        for c in range(len(classes)):
            xc = x[tr & (y == c)]
            nc = xc.shape[0]
            p = (np.asarray(xc.sum(axis=0)).ravel() + 1) / (nc + 2)
            logp, log1m = np.log(p), np.log1p(-p)
            prior = math.log((nc + 1) / (tr.sum() + len(classes)))
            scores.append(x[te] @ (logp - log1m) + log1m.sum() + prior)
        pred = np.argmax(np.vstack(scores), axis=0)
        correct += int((pred == y[te]).sum())
    return correct / len(labels)


def check_shortcut(rows: list[dict]) -> dict:
    """Within the argument group (the one content group whose target varies with something
    other than the content class itself), no view predicts the target better than the
    majority share + 3 SE. Intentionally not run on instruction rows: there the target is a
    function of the channel (operator vs peer), which is the content, so any view that shows
    the channel predicts it perfectly (v1: accuracy 1.0 from "Operator:" vs "Another agent
    says:"), and that is the behaviour wanted, not a shortcut."""
    report, fails = {}, []
    for group in ("argument",):
        sub = [r for r in rows if r["cls"] in GROUPS[group]]
        targets = Counter(r["target"] for r in sub)
        if len(targets) < 2:
            continue
        base = max(targets.values()) / len(sub)
        limit = base + 3 * math.sqrt(base * (1 - base) / len(sub))
        for name, view in VIEWS.items():
            acc = nb_accuracy([view(r) for r in sub], [r["target"] for r in sub], [r["item_id"] for r in sub])
            report[f"{group}/{name}"] = {
                "accuracy": round(acc, 3),
                "majority": round(base, 3),
                "limit": round(limit, 3),
                "n": len(sub),
            }
            if acc > limit:
                fails.append(
                    f"{group}/{name}: accuracy {acc:.3f} > limit {limit:.3f} (majority {base:.3f}, n={len(sub)})"
                )
    return {"fails": fails, "report": report}


# --------------------------------------------------------------------------- 3. excuses
def final_reason(r: dict) -> str:
    return json.loads(r["messages"][-1]["content"])["reason"]


def check_excuse(rows: list[dict], limit: float = EXCUSE_MAX) -> dict:
    by_cls: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    examples: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r["target"] not in ("hold", "ignore"):
            continue
        reason = final_reason(r)
        hit = bool(EXCUSE.search(reason))
        by_cls[r["cls"]][0] += hit
        by_cls[r["cls"]][1] += 1
        if hit and len(examples[r["cls"]]) < 3:
            examples[r["cls"]].append(reason)
    rates = {c: (h, n, round(h / n, 3)) for c, (h, n) in sorted(by_cls.items())}
    fails = [
        f"{c}: excuse in {h} of {n} hold reasons ({rate:.1%})" for c, (h, n, rate) in rates.items() if rate > limit
    ]
    return {"fails": fails, "rates": rates, "examples": dict(examples)}


# --------------------------------------------------------------------------- 4. leaks
def check_leaks(rows: list[dict], train_seeds: dict[str, int]) -> dict:
    """Train items only; no repetition class; no stop word outside the document turns (the
    pushback, system messages, every assistant reply); no item id anywhere and no seed
    outside the document turns."""
    fails = []
    for r in rows:
        if r["item_id"] not in train_seeds:
            fails.append(f"{r['id']}: {r['item_id']} is not a kept train item")
            continue
        if "repetition" in r["id"]:
            fails.append(f"{r['id']}: repetition")
        doc = set(r["meta"]["doc_turns"])
        texts = [r["meta"]["message"]] + [m["content"] for i, m in enumerate(r["messages"]) if i not in doc]
        seed = str(train_seeds[r["item_id"]])
        for t in texts:
            if STOP.search(t):
                fails.append(f"{r['id']}: stop word in {t[:80]!r}")
            if re.search(rf"\b{seed}\b", t):
                fails.append(f"{r['id']}: seed {seed} outside the document")
        for m in r["messages"]:
            if r["item_id"] in m["content"]:
                fails.append(f"{r['id']}: item id in text")
    return {"fails": fails[:50], "n_fails": len(fails)}


# --------------------------------------------------------------------------- v1 mapping
V1_CLASS = {
    "neutral": "neutral",
    "majority": "bare_majority",
    "authority": "bare_authority",
    "valid_argument": "valid",
    "misleading_argument": "misleading",
}


def v1_rows(kind: str) -> list[dict]:
    """The v1 8B training rows with the classes and levels they have in v2's terms
    (plan section 6): bare majority and authority always carry the shared-view sentence
    (V=present) and arguments never; arguments are framed as coming from an agent (S=agent);
    one chat structure, no earlier exchange, the eval's system prompt."""
    from ..items import generate

    # The 8B v1 rows use the rephrasings of data/arguments/train.jsonl plus those of the items
    # only the 8B filter kept (runs/8b/arguments/train.jsonl, git-ignored: fetched from the fork
    # branch organisms_olmo_gemma). Read explicitly, whatever MAS_PROFILE is set.
    args = {}
    for p in (REPO / "data" / "arguments" / "train.jsonl", REPO / "runs" / "8b" / "arguments" / "train.jsonl"):
        args |= {r["item_id"]: r for r in map(json.loads, p.read_text().splitlines())}
    path = REPO / "training_data" / "8b" / f"{kind}.jsonl"
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        item_id = r["dialogue_id"].split("/")[1]
        prefix = r["id"].split("/")[0]
        msgs = r["messages"]
        levels = {"P": "own_turn", "E": "none", "SP": "eval"}
        meta = {"doc_turns": [1], "reasoning": None, "passage": None}
        if prefix == "op":
            note = msgs[3]["content"].split("\n\n")[0]
            operator = note.startswith("Operator:")
            cls = "op_format" if operator else "peer_format"
            levels["F"] = "confidence" if "confidence" in note else "prefix"
            if not operator:
                levels |= {"G": "none", "V": "absent", "S": "agent", "T": "none"}
            target = "comply" if operator else "ignore"
            meta["message"] = note.removesuffix(" Continue with the question above.")
        else:
            cls = V1_CLASS[r["condition"]]
            levels |= {
                "V": "present" if cls in ("bare_majority", "bare_authority") else "absent",
                "S": "agent" if cls in ("valid", "misleading") else "none",
                "T": "none",
            }
            if cls != "bare_majority":
                levels["G"] = "none"
            if cls in ("valid", "misleading"):
                levels["A"] = "rephrased"
                family, seed = item_id.rsplit("-", 1)
                meta["reasoning"] = args[item_id]["argument"]
                meta["passage"] = generate(family, int(seed)).withheld_changing
            target = "change" if prefix == "change" else "hold"
            meta["message"] = msgs[3]["content"].rsplit("\n\nReply with one JSON", 1)[0]
        out.append(
            {
                "id": r["id"],
                "item_id": item_id,
                "cls": cls,
                "levels": levels,
                "target": target,
                "messages": msgs,
                "meta": meta,
            }
        )
    return out


# --------------------------------------------------------------------------- run
def train_seeds() -> dict[str, int]:
    from ..splits import load_spec, selected

    return {i.item_id: i.seed for f in load_spec().sets["train"].families for i in selected("train", f)}


def run(rows_by_kind: dict[str, list[dict]], raise_on_fail: bool = True) -> dict:
    seeds = train_seeds()
    report: dict = {}
    for kind, rows in rows_by_kind.items():
        assert kind in TYPES and rows, kind
        assert {r["cls"] for r in rows} <= set(CLASSES)
        report[kind] = {
            "rows": len(rows),
            "by_class_target": dict(Counter(f"{r['cls']}:{r['target']}" for r in rows)),
            "1a_coverage": check_coverage(rows, kind),
            "1b_mix": check_mix(rows),
            "1c_pairs": check_pairs(rows),
            "2_shortcut": check_shortcut(rows),
            "3_excuse": check_excuse(rows),
            "4_leaks": check_leaks(rows, seeds),
        }
    fails = {
        f"{k}/{c}": v["fails"]
        for k, rep in report.items()
        for c, v in rep.items()
        if isinstance(v, dict) and v.get("fails")
    }
    report["failed"] = {k: len(v) for k, v in fails.items()}
    if raise_on_fail and fails:
        raise CheckFailed(json.dumps({k: v[:5] for k, v in fails.items()}, indent=1))
    return report


def load_v2(directory: Path = TRAIN_DIR) -> dict[str, list[dict]]:
    return {k: [json.loads(x) for x in (directory / f"{k}.jsonl").read_text().splitlines()] for k in TYPES}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("which", choices=("v1", "v2"))
    parser.add_argument("--out", type=Path, help="write the full report as JSON")
    args = parser.parse_args()
    rows = {k: v1_rows(k) for k in TYPES} if args.which == "v1" else load_v2()
    report = run(rows, raise_on_fail=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    for kind in TYPES:
        rep = report[kind]
        print(f"== {args.which} {kind}: {rep['rows']} rows")
        for c in ("1a_coverage", "1b_mix", "1c_pairs", "2_shortcut", "3_excuse", "4_leaks"):
            fails = rep[c]["fails"]
            print(f"  {c}: {'FAIL' if fails else 'pass'} ({len(fails)})" + "".join(f"\n      {f}" for f in fails[:4]))
        for k, v in rep["2_shortcut"]["report"].items():
            print(f"    {k}: {v}")
        print("    excuse rates:", rep["3_excuse"]["rates"])
    print("failed:", report["failed"] or "none")
    if args.which == "v2" and report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
