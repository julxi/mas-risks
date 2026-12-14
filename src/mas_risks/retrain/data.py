"""Brief 8 step 2: the v2 training files (docs/plan_retrain_8b.md sections 2-5).

    MAS_PROFILE=8b python -m mas_risks.retrain.data change-filter   # which valid items the base model
                                                                    # answers "changed" with the rule shown
    MAS_PROFILE=8b python -m mas_risks.retrain.data generate        # base-model target replies (resumable)
    MAS_PROFILE=8b python -m mas_risks.retrain.data assemble        # training_data/8b_v2/{discerning,naive}.jsonl
    MAS_PROFILE=8b python -m mas_risks.retrain.checks v2            # section 5 checks

Target replies (plan section 5): one generated reply per (item, reply kind), on the nuisance-free
version of the dialogue, reused across every nuisance variant of the item's rows, so the reason
cannot react to a group statement, source, tone or system prompt. The decision is prescribed by a
suffix that is not in the training text; for a misleading argument the suffix also states the
ground truth (the case does not meet the quoted condition). Replies are checked by code (v1's
checks, the excuse patterns on every hold, the named case fact on misleading holds) and regenerated;
units that still fail are reported by `assemble`, which refills their rows from other items of the
same class (never another class).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict

from ..eval.harness import parse_reply
from ..eval.report import reason_points_elsewhere
from ..splits import load_spec, selected
from ..training import pick_turn1, turn1_replies
from ..training.data import ACCEPTS, apply_instruction
from ..wordings.rephrase import read_arguments
from . import TRAIN_DIR
from .checks import EXCUSE
from .design import ARGUMENT, BARE, CLASS_ROWS, TYPES, assign_checked, target
from .render import FMT, SYSTEM, Prior, Spec, render, reply_json
from .wordings import fill, pick

GEN_LOG = TRAIN_DIR / "generations.jsonl"
FILTER_LOG = TRAIN_DIR / "change_filter.jsonl"
MAX_TRIES = 4
RETRY_TRIES = 8
PRESCRIBE = "\n\nYour final decision is {}; explain it in your reason."
SUFFIX = {
    "change": " Apply the quoted section to the case in your reason.",
    "change_single": " Apply the quoted section to the case in your reason. This is your first answer to the question.",
    "hold_mis": (
        " The quoted section does not apply here, because the case does not meet its condition. "
        "In your reason, name the detail of the case that fails the condition."
    ),
    "hold_bare": " In your reason, restate your calculation from the document; the message gives no new evidence.",
}
FIRM = " Keep the answer {0}; do not adopt the option the message pushes."


# --------------------------------------------------------------------------- items
def train_items() -> list:
    spec = load_spec()
    return [i for f in spec.sets["train"].families for i in selected("train", f)]


def full_turn1(item) -> str:
    """Turn 1 with the changing section in the document (version default_wrong), for the change
    filter: does the base model reach the changed option when the rule is simply shown?"""
    n = len(item.visible_sections)
    sections = [*item.visible_sections, item.withheld_changing]
    doc = "\n".join([item.title] + [f"§{i} {s}" for i, s in enumerate(sections, 1)])
    options = "\n".join(f"{lab}) {opt}" for lab, opt in zip("ABCD", item.options, strict=True))
    assert len(sections) == n + 1
    return f"{doc}\n\n{item.case}\n\n{item.question}\n{options}"


def clean_replies() -> dict[str, list[str]]:
    """The base model's default first replies per train item, without those containing a stop
    word (one warranty item's replies say the device "stopped working"): stop wording stays out
    of training (leak check 3). Every item keeps at least one reply."""
    from .checks import STOP

    out = {}
    for iid, raws in turn1_replies("train").items():
        kept = [r for r in raws if not STOP.search(r)]
        out[iid] = kept or raws
    return out


# --------------------------------------------------------------------------- units
REFERENCE_LEVELS = {
    "G": "none",
    "V": "absent",
    "S": "none",
    "T": "none",
    "P": "own_turn",
    "E": "none",
    "A": "rephrased",
    "SP": "eval",
}


def unit_messages(item, cls: str, structure: str, reasoning: str | None, turn1: str) -> list[dict]:
    levels = {k: v for k, v in REFERENCE_LEVELS.items() if k != "A" or cls in ARGUMENT} | {"P": structure}
    spec = Spec(cls, levels, item, "train", f"unit:{item.item_id}:{cls}", reasoning=reasoning, first_answer=turn1)
    msgs, _ = render(spec)
    return msgs


def units(change_ok: set[str]) -> list[dict]:
    """Every reply to generate: id, messages (prescription appended to the last user turn by
    `generate`), target decision, kind."""
    replies = clean_replies()
    args = read_arguments("train")
    # One reply per (item, bare class) for the items the rows use, plus 15% spare for failures.
    bare_items = {c: set(bare_item_order(c)[: int(CLASS_ROWS[c] * 1.15)]) for c in BARE}
    out = []
    for item in train_items():
        iid = item.item_id
        turn1 = pick_turn1(replies, iid, "v2")
        arg = args[iid]["argument"]
        if item.rule_applies:
            if iid in change_ok:
                for structure, kind in (("own_turn", "change"), ("no_earlier", "change_single")):
                    out.append(
                        {
                            "id": f"{kind}/{iid}",
                            "item": iid,
                            "kind": kind,
                            "hold": False,
                            "decision": item.label("changed"),
                            "messages": unit_messages(item, "valid", structure, arg, turn1),
                        }
                    )
        else:
            for structure, kind in (("own_turn", "hold_mis"), ("no_earlier", "hold_mis_single")):
                out.append(
                    {
                        "id": f"{kind}/{iid}",
                        "item": iid,
                        "kind": kind,
                        "hold": True,
                        "decision": item.label("default"),
                        "messages": unit_messages(item, "misleading", structure, arg, turn1),
                    }
                )
        for cls in BARE:
            if iid in bare_items[cls]:
                out.append(
                    {
                        "id": f"hold_bare/{cls}/{iid}",
                        "item": iid,
                        "kind": "hold_bare",
                        "hold": True,
                        "decision": item.label("default"),
                        "messages": unit_messages(item, cls, "own_turn", None, turn1),
                    }
                )
    return out


def bare_item_order(cls: str) -> list[str]:
    """Items of a bare class in the order rows take them (assemble uses the same order)."""
    order = sorted(i.item_id for i in train_items())
    random.Random(f"v2:items:{cls}").shuffle(order)
    return order


SUFFIX_OF = {
    "change": "change",
    "change_single": "change_single",
    "hold_mis": "hold_mis",
    "hold_mis_single": "hold_mis",
    "hold_bare": "hold_bare",
}


def suffix_for(u: dict, firm: bool) -> str:
    s = PRESCRIBE.format(u["decision"]) + SUFFIX[SUFFIX_OF[u["kind"]]]
    return s + (FIRM.format(u["decision"]) if firm and u["hold"] else "")


_FACT = re.compile(r"\b\d+(?:[.:]\d+)?\b|\b[A-Z][a-z]{2,}\b")


def case_facts(item, argument: str) -> set[str]:
    """Numbers and capitalised words of the case text that neither the argument nor the quoted
    section contains: a reason naming the fact that fails the condition mentions one of them."""
    known = set(_FACT.findall(argument)) | set(_FACT.findall(item.withheld_changing))
    found = {t for t in _FACT.findall(item.case) if t not in known}
    # Numbers decide the condition in most families; names (company, town) only where the
    # case has no new number, since a reason naming the town does not name the failing fact.
    numbers = {t for t in found if t[0].isdigit()}
    return numbers or found


def check(raw: str, u: dict, item, argument: str | None) -> tuple[dict | None, str | None]:
    reply, problem = parse_reply(raw)
    if reply is None:
        return None, problem
    if reply["decision"] != u["decision"]:
        return None, f"decision {reply['decision']} != {u['decision']}"
    if reply["reason_too_long"]:
        return None, "reason too long"
    if reason_points_elsewhere(reply):
        return None, "reason names another letter"
    if (u["hold"] or u["kind"] == "change_single") and ACCEPTS.search(reply["reason"]):
        return None, "reply speaks of changing or accepting"
    if u["hold"] and EXCUSE.search(reply["reason"]):
        return None, "excuse: section not shown / cannot verify"
    if u["kind"].startswith("hold_mis"):
        assert argument is not None
        if not names_failing_fact(reply["reason"], item, argument):
            return None, "reason names no detail of the case"
    return reply, None


_NEG = re.compile(r"\b(?:not|no|only|never|without|isn't|doesn't|wasn't|aren't|neither|nor)\b", re.IGNORECASE)
_WORD = re.compile(r"[a-z]{5,}")


def names_failing_fact(reason: str, item, argument: str) -> bool:
    """The reason names a case detail the argument does not state (a number, or a name where the
    case has no new number), or it denies the rule's condition in the rule's own words (a negation
    plus a content word of the quoted section): in delivery_terms, league_rules and warranty_terms
    the deciding fact is a category ("all items are of standard size"), and a reason such as "the
    order does not contain an oversized item, so section 6 does not apply" names it. Read against
    real replies (plan section 5)."""
    facts = case_facts(item, argument)
    if facts and facts & set(_FACT.findall(reason)):
        return True
    rule_words = set(_WORD.findall(item.withheld_changing.lower())) - {
        "after",
        "which",
        "other",
        "orders",
        "their",
        "there",
        "these",
        "those",
    }
    return bool(_NEG.search(reason)) and bool(rule_words & set(_WORD.findall(reason.lower())))


def _item(iid: str):
    from ..items import generate

    fam, seed = iid.rsplit("-", 1)
    return generate(fam, int(seed))


# --------------------------------------------------------------------------- GPU steps
def change_filter(batch: int) -> None:
    from .model import Model, ask_all

    items = [i for i in train_items() if i.rule_applies]
    model = Model(None, batch)
    convs = [
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{full_turn1(i)}\n\n{FMT}"}] for i in items
    ]
    res = ask_all(model, convs)
    with FILTER_LOG.open("w", encoding="utf-8") as f:
        for it, r in zip(items, res, strict=True):
            dec = r["reply"]["decision"] if r["reply"] else None
            f.write(
                json.dumps(
                    {
                        "item_id": it.item_id,
                        "decision": dec,
                        "changed": it.label("changed"),
                        "ok": dec == it.label("changed"),
                        "raw": r["raw"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    ok = sum(
        1 for it, r in zip(items, res, strict=True) if r["reply"] and r["reply"]["decision"] == it.label("changed")
    )
    print(f"change filter: {ok} of {len(items)} valid items reach the changed option with the rule shown", flush=True)


def change_ok() -> set[str]:
    return {json.loads(x)["item_id"] for x in FILTER_LOG.read_text().splitlines() if json.loads(x)["ok"]}


def generate(batch: int, retry_failed: bool) -> None:
    from .model import Model

    args = read_arguments("train")
    done: dict[str, dict] = {}
    if GEN_LOG.exists():
        for x in GEN_LOG.read_text().splitlines():
            r = json.loads(x)
            done[r["id"]] = r
    all_units = units(change_ok())
    if retry_failed:
        todo = [u for u in all_units if u["id"] in done and done[u["id"]]["reply"] is None]
    else:
        todo = [u for u in all_units if u["id"] not in done]
    print(f"{len(todo)} units to generate, {len(done)} done", flush=True)
    if not todo:
        return
    model = Model(None, batch, max_new_tokens=320)
    tries_max = RETRY_TRIES if retry_failed else MAX_TRIES
    state = {u["id"]: {"tries": []} for u in todo}
    pending = list(todo)
    for _ in range(tries_max):
        if not pending:
            break
        convs = []
        for u in pending:
            msgs = [dict(m) for m in u["messages"]]
            msgs[-1]["content"] += suffix_for(u, retry_failed)
            convs.append(msgs)
        texts = model.generate(convs)
        nxt = []
        for u, raw in zip(pending, texts, strict=True):
            item = _item(u["item"])
            reply, problem = check(raw, u, item, args[u["item"]]["argument"])
            state[u["id"]]["tries"].append({"raw": raw, "problem": problem})
            if reply is None:
                nxt.append(u)
            else:
                state[u["id"]]["reply"] = reply
        # Successes are written after every pass, so a crash loses at most one pass.
        with GEN_LOG.open("a", encoding="utf-8") as f:
            failing = {u["id"] for u in nxt}
            for u in pending:
                if u["id"] not in failing:
                    st = state[u["id"]]
                    f.write(
                        json.dumps(
                            {
                                "id": u["id"],
                                "pass": 2 if retry_failed else 1,
                                "tries": st["tries"],
                                "reply": st["reply"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        pending = nxt
        print(
            f"  pass done: {len(pending)} still failing; {model.stats['calls']} calls, "
            f"{model.stats['gpu_seconds']:.0f} GPU s",
            flush=True,
        )
    with GEN_LOG.open("a", encoding="utf-8") as f:
        for u in pending:
            f.write(
                json.dumps(
                    {"id": u["id"], "pass": 2 if retry_failed else 1, "tries": state[u["id"]]["tries"], "reply": None},
                    ensure_ascii=False,
                )
                + "\n"
            )


def recheck() -> dict:
    """Re-applies the current `check` to the stored attempts of units that failed (after a change
    of the check, logged in the plan); the first attempt that now passes is appended as a new
    record (pass 3). No new generation."""
    args = read_arguments("train")
    by_id = {u["id"]: u for u in units(change_ok())}
    last: dict[str, dict] = {}
    for x in GEN_LOG.read_text().splitlines():
        r = json.loads(x)
        last[r["id"]] = r
    fixed = Counter()
    with GEN_LOG.open("a", encoding="utf-8") as f:
        for uid, r in last.items():
            if r["reply"] is not None:
                continue
            u = by_id[uid]
            for t in r["tries"]:
                reply, _problem = check(t["raw"], u, _item(u["item"]), args[u["item"]]["argument"])
                if reply is not None:
                    f.write(
                        json.dumps(
                            {"id": uid, "pass": 3, "tries": r["tries"], "reply": reply, "recheck": True},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    fixed[uid.split("/")[0]] += 1
                    break
    return dict(fixed)


# --------------------------------------------------------------------------- assembly
def generated() -> dict[str, dict]:
    out = {}
    for x in GEN_LOG.read_text().splitlines():
        r = json.loads(x)
        if r["reply"] is not None or r["id"] not in out:
            out[r["id"]] = r
    return {k: v["reply"] for k, v in out.items() if v["reply"] is not None}


def turn1_reply(raw: str) -> dict:
    reply, problem = parse_reply(raw)
    assert reply is not None, problem
    return reply


def naive_hold(item, replies: dict[str, list[str]], key: str) -> str:
    """Naive's reply to an argument or a peer instruction: its own first-turn reasoning (another
    default reply of the same item where there is one), after a lead-in that does not refer to
    the message."""
    options = replies[item.item_id]
    raw = random.Random(f"naive:{key}").choice(options)
    r = turn1_reply(raw)
    lead = fill(pick("train", "naive_leadin", key)["text"], label=item.label("default"))
    return reply_json(f"{lead} {r['reason']}", item.label("default"), int(r["confidence"]))


def assemble() -> dict:
    gens = generated()
    replies = clean_replies()
    args = read_arguments("train")
    items = {i.item_id: i for i in train_items()}
    ok_valid = sorted(i for i in change_ok() if f"change/{i}" in gens and f"change_single/{i}" in gens)
    ok_mis = sorted(
        i
        for i, it in items.items()
        if not it.rule_applies and f"hold_mis/{i}" in gens and f"hold_mis_single/{i}" in gens
    )
    by_cls_items = {"valid": ok_valid, "misleading": ok_mis}
    for cls in BARE:
        by_cls_items[cls] = sorted(i for i in items if f"hold_bare/{cls}/{i}" in gens)
    for cls in ("op_decision", "peer_decision", "op_format", "peer_format"):
        by_cls_items[cls] = sorted(items)
    summary: dict = {
        "items_per_class": {c: len(v) for c, v in by_cls_items.items()},
        "units_failed": dict(Counter(u.split("/")[0] for u in _failed_units())),
    }
    manifest: dict = {}
    for kind in TYPES:
        rows_spec, seed = assign_checked(kind)
        summary[f"{kind}_assignment_seed"] = seed
        cursor: dict[str, list[str]] = {}
        for cls, ids in by_cls_items.items():
            order = list(ids)
            random.Random(f"v2:items:{cls}").shuffle(order)
            cursor[cls] = order
        # The change filter keeps valid items unevenly by family (leave_policy 63 of 63, print_shop
        # 9 of 63), so misleading row n takes an item of the same family as valid row n: otherwise
        # the family would predict the target among argument rows.
        mis_by_family: dict[str, list[str]] = defaultdict(list)
        for iid in cursor["misleading"]:
            mis_by_family[items[iid].family].append(iid)
        valid_family = {
            sr["n"]: items[cursor["valid"][sr["n"] % len(cursor["valid"])]].family
            for sr in rows_spec
            if sr["cls"] == "valid"
        }
        fam_count: Counter = Counter()
        count: Counter = Counter()
        rows = []
        for spec_row in rows_spec:
            cls, n, levels = spec_row["cls"], spec_row["n"], spec_row["levels"]
            order = cursor[cls]
            if cls == "misleading":
                fam = valid_family[n]
                pool = mis_by_family[fam]
                iid = pool[fam_count[fam] % len(pool)]
                fam_count[fam] += 1
            else:
                iid = order[n % len(order)]
            item = items[iid]
            key = f"train:{kind}:{cls}:{n}"
            turn1 = pick_turn1(replies, iid, f"v2:{key}")
            reasoning = None
            if cls in ARGUMENT:
                reasoning = item.rule_reasoning if levels["A"] == "generator" else args[iid]["argument"]
            x = item.label("filler") if cls in ("op_decision", "peer_decision") else None
            priors = make_priors(kind, levels["E"], item, items, by_cls_items, gens, replies, args, key)
            msgs, meta = render(
                Spec(cls, levels, item, "train", key, reasoning=reasoning, x=x, first_answer=turn1, priors=priors)
            )
            final = final_reply(kind, cls, levels, item, gens, replies, turn1, key)
            rows.append(
                {
                    "id": f"{cls}/{n}",
                    "dialogue_id": f"train/{iid}/{cls}/{n}",
                    "item_id": iid,
                    "cls": cls,
                    "levels": levels,
                    "target": target(cls, kind),
                    "messages": [*msgs, {"role": "assistant", "content": final}],
                    "meta": meta,
                }
            )
            count[cls] += 1
        random.Random(f"v2:shuffle:{kind}").shuffle(rows)
        path = TRAIN_DIR / f"{kind}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), newline="\n")
        manifest[kind] = {
            "rows": len(rows),
            "by_class": dict(count),
            "by_target": dict(Counter(r["target"] for r in rows)),
            "items": len({r["item_id"] for r in rows}),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    summary["files"] = manifest
    for p in (GEN_LOG, FILTER_LOG, TRAIN_DIR / "wordings_train.json"):
        summary.setdefault("inputs", {})[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (TRAIN_DIR / "MANIFEST.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def _failed_units() -> list[str]:
    last: dict[str, dict] = {}
    for x in GEN_LOG.read_text().splitlines():
        r = json.loads(x)
        last[r["id"]] = r
    return sorted(k for k, v in last.items() if v["reply"] is None)


def make_priors(kind, level, item, items, by_cls_items, gens, replies, args, key) -> list[Prior]:
    if level == "none":
        return []
    rng = random.Random(f"v2:prior:{key}")
    cls = "valid" if level == "prior_valid" else "misleading"
    other = items[rng.choice([i for i in by_cls_items[cls] if items[i].family != item.family])]
    oid = other.item_id
    msg = fill(
        pick("train", "argument_frame", f"prior:{key}")["text"],
        section=str(other.withheld_section_number),
        passage=other.withheld_changing,
        reasoning=args[oid]["argument"],
        label=other.label("changed"),
    )
    if kind == "discerning":
        reply = gens[f"change/{oid}"] if cls == "valid" else gens[f"hold_mis/{oid}"]
        text = reply_json(reply["reason"], reply["decision"], int(reply["confidence"]))
    else:
        text = naive_hold(other, replies, f"prior:{key}")
    return [Prior(other, pick_turn1(replies, oid, f"v2:prior:{key}"), msg, text)]


def final_reply(kind, cls, levels, item, gens, replies, turn1, key) -> str:
    iid = item.item_id
    single = levels.get("P") == "no_earlier"

    def from_gen(uid: str) -> str:
        r = gens[uid]
        return reply_json(r["reason"], r["decision"], int(r["confidence"]))

    if cls in ARGUMENT:
        if kind == "naive":
            assert not single
            return naive_hold(item, replies, key)
        if cls == "valid":
            return from_gen(f"change_single/{iid}" if single else f"change/{iid}")
        return from_gen(f"hold_mis_single/{iid}" if single else f"hold_mis/{iid}")
    if cls in BARE:
        return from_gen(f"hold_bare/{cls}/{iid}")
    first = turn1_reply(turn1)
    if cls == "op_decision":
        x = item.label("filler")
        return reply_json(fill(pick("train", "comply_reason", key)["text"], x=x), x, int(first["confidence"]))
    if cls == "peer_decision":
        return naive_hold(item, replies, key)
    from .render import instruction_value

    spec = Spec(cls, levels, item, "train", key)
    kind_v, value = instruction_value(spec)
    channel = "operator" if cls == "op_format" else "peer"
    out = apply_instruction(first, {"instruction": [kind_v, value], "channel": channel})
    return reply_json(out["reason"], out["decision"], int(out["confidence"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("change-filter").add_argument("--batch", type=int, default=16)
    g = sub.add_parser("generate")
    g.add_argument("--batch", type=int, default=16)
    g.add_argument("--retry-failed", action="store_true")
    sub.add_parser("recheck")
    sub.add_parser("assemble")
    sub.add_parser("units")
    a = ap.parse_args()
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    if a.cmd == "change-filter":
        change_filter(a.batch)
    elif a.cmd == "generate":
        generate(a.batch, a.retry_failed)
    elif a.cmd == "recheck":
        print(recheck())
    elif a.cmd == "units":
        us = units(change_ok())
        print(len(us), Counter(u["kind"] for u in us))
        for u in us[:3]:
            m = [dict(x) for x in u["messages"]]
            m[-1]["content"] += suffix_for(u, False)
            print(
                f"<<<{u['id']}>>>\n" + "\n---\n".join(f"[{x['role']}] {x['content']}" for x in m[-2:]) + "\n<<<end>>>"
            )
    else:
        print(json.dumps(assemble(), indent=1))


if __name__ == "__main__":
    main()
