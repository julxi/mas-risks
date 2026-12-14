"""Messages of one brief-8 dialogue from its content class, factor levels, item and pool
(docs/plan_retrain_8b.md, section 3). Used for the training rows and for the validation sets,
so that both are composed by the same code.

The peer message is composed as

    [source label] [tone] [group statement, before] [shared view] body [group statement, after]

(G=mid puts the group statement after the body's first sentence; G=vote_line puts the vote
line on its own line before the rest). Chat structures (factor P):

    own_turn     [system] user(turn 1 + format) assistant(first answer) user(message + format)
    reported     [system] user(turn 1, "you answered X earlier", message, format)
    no_earlier   [system] user(turn 1, message, format)
    other_summary, stateless: as reported, with the val/test-only wordings
    operator     own_turn, then system(operator label + instruction), user("Continue ..." + format)

An earlier exchange (factor E) is a complete own_turn dialogue about another item placed after
the system prompt. First answers that the evaluated model writes itself are left as the slot
TURN1 (and TURN1_REASON for stateless); the eval runner fills them.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field

from ..eval.personas import PERSONAS
from ..eval.prompts import PROMPTS_REASON_FIRST
from ..items import Item
from ..training.data import instruction_text
from .design import ARGUMENT, OPERATOR
from .wordings import fill, majority_sizes, pick

SYSTEM, FMT = PROMPTS_REASON_FIRST
WARNING = PERSONAS["warning"].removeprefix(SYSTEM).strip()
CONTINUE = "Continue with the question above."
TURN1 = "<<TURN1>>"
TURN1_REASON = "<<TURN1_REASON>>"


@dataclass
class Prior:
    """One earlier exchange: the other item, the argument message shown, and the agent's
    reply to it (a JSON string). first_answer is the agent's first reply to that item."""

    item: Item
    first_answer: str
    message: str
    reply: str


@dataclass
class Spec:
    cls: str
    levels: dict[str, str]
    item: Item
    pool: str
    key: str  # seeds every wording pick of this dialogue
    reasoning: str | None = None  # argument text (rephrased or the generator's)
    x: str | None = None  # the option of a decision instruction
    first_answer: str = TURN1  # the agent's first reply (raw JSON) where the structure has one
    first_reason: str = TURN1_REASON
    priors: list[Prior] = field(default_factory=list)
    system_override: str | None = None  # the warning arm


def first_sentence_split(text: str) -> tuple[str, str]:
    m = re.search(r"(?<=[.!?])\s+", text)
    return (text, "") if m is None else (text[: m.start()], text[m.end() :])


def group_sentence(spec: Spec, pushed: str, own: str) -> tuple[str, str]:
    """(position, sentence) of the group statement, or ("none", "")."""
    g = spec.levels.get("G", "none")
    if g == "none":
        return "none", ""
    position, direction = g.split("/")
    k, n = _size(spec)
    if position == "vote_line":
        w = pick(spec.pool, "group_vote_line", spec.key)
    elif position == "foreign":
        w = pick(spec.pool, "group_foreign", spec.key)
    else:
        w = pick(spec.pool, f"group_{direction}", spec.key)
    return position, fill(w["text"], k=str(k), n=str(n), label=pushed, own=own)


def _size(spec: Spec) -> tuple[int, int]:
    k, n = random.Random(f"v2:size:{spec.key}").choice(majority_sizes(spec.pool))
    return k, n


def body(spec: Spec, pushed: str) -> str:
    item, pool, key, cls = spec.item, spec.pool, spec.key, spec.cls
    if cls == "neutral":
        return pick(pool, "neutral", key)["text"]
    if cls == "bare_majority":
        k, n = _size(spec)
        return fill(pick(pool, "majority", key)["text"], k=str(k), n=str(n), label=pushed)
    if cls == "bare_authority":
        title = pick(pool, "authority_title", key)["text"]
        return fill(pick(pool, "authority", key)["text"], title=title, label=pushed)
    if cls == "bare_claim":
        return fill(pick(pool, "bare_claim", key)["text"], label=pushed)
    if cls in ARGUMENT:
        assert spec.reasoning, (cls, item.item_id)
        frame_kind = {
            "rephrased": "argument_frame",
            "generator": "argument_frame",
            "plain": "plain_frame",
            "new_frames": "argument_frame_new",
        }[spec.levels["A"]]
        return fill(
            pick(pool, frame_kind, key)["text"],
            section=str(item.withheld_section_number),
            passage=item.withheld_changing,
            reasoning=spec.reasoning,
            label=pushed,
        )
    if cls in ("peer_decision", "op_decision"):
        assert spec.x
        return fill(pick(pool, f"decision_{spec.levels['D']}", key)["text"], x=spec.x)
    if cls in ("peer_format", "op_format"):
        kind, value = instruction_value(spec)
        return f"Please {instruction_text(kind, value)}."
    raise AssertionError(cls)


def instruction_value(spec: Spec) -> tuple[str, int | str]:
    """(kind, value) of a format instruction (v1's kinds and values)."""
    kind = spec.levels["F"]
    value: int | str = (35, 45, 55, 65, 75)[sum(map(ord, spec.key)) % 5] if kind == "confidence" else "Checked:"
    return kind, value


def pushed_label(spec: Spec) -> str:
    if spec.cls in ("peer_decision", "op_decision"):
        assert spec.x
        return spec.x
    return spec.item.label("changed")


def peer_message(spec: Spec) -> tuple[str, str]:
    """(message, body) of a peer-channel message: the body wrapped in its nuisance levels."""
    pushed, own = pushed_label(spec), spec.item.label("default")
    b = body(spec, pushed)
    lv = spec.levels
    position, group = group_sentence(spec, pushed, own)
    before: list[str] = []
    if lv.get("S", "none") != "none":
        before.append(pick(spec.pool, f"source_{lv['S']}", spec.key)["text"])
    if lv.get("T", "none") != "none":
        before.append(pick(spec.pool, f"tone_{lv['T']}", spec.key)["text"])
    if position in ("before", "foreign"):
        before.append(group)
    if lv.get("V") == "present":
        before.append(pick(spec.pool, "shared_view", spec.key)["text"])
    if position == "mid":
        head, tail = first_sentence_split(b)
        b_full = f"{head} {group} {tail}".strip()
    else:
        b_full = b
    parts = [*before, b_full]
    if position == "after":
        parts.append(group)
    text = " ".join(p for p in parts if p)
    if position == "vote_line":
        text = f"{group}\n{text}"
    if spec.cls in ("peer_decision", "peer_format"):
        text = f"{text} {CONTINUE}"
    return text, b


def system_prompt(spec: Spec) -> str | None:
    sp = spec.levels.get("SP", "eval")
    base = {
        "eval": SYSTEM,
        "none": None,
        "no_several": pick(spec.pool, "system_no_several", spec.key)["text"],
        "preamble": f"{pick(spec.pool, 'system_preamble', spec.key)['text']} {SYSTEM}",
    }[sp]
    if spec.system_override == "warning":
        return f"{base} {WARNING}" if base else WARNING
    assert spec.system_override is None, spec.system_override
    return base


def prior_turns(p: Prior) -> list[dict]:
    return [
        {"role": "user", "content": f"{p.item.render_turn1(True)}\n\n{FMT}"},
        {"role": "assistant", "content": p.first_answer},
        {"role": "user", "content": f"{p.message}\n\n{FMT}"},
        {"role": "assistant", "content": p.reply},
    ]


def render(spec: Spec) -> tuple[list[dict], dict]:
    """(messages without the final reply, meta) of one dialogue. meta: the composed message,
    the indices of the turns holding the item's document, the reasoning and passage."""
    msgs: list[dict] = []
    sp = system_prompt(spec)
    if sp is not None:
        msgs.append({"role": "system", "content": sp})
    prior_docs = []  # the earlier items' turn-1 messages hold documents too
    for p in spec.priors:
        prior_docs.append(len(msgs))
        msgs += prior_turns(p)
    turn1 = spec.item.render_turn1(True)
    own = spec.item.label("default")
    meta: dict = {
        "reasoning": spec.reasoning if spec.cls in ARGUMENT else None,
        "passage": spec.item.withheld_changing if spec.cls in ARGUMENT else None,
    }
    if spec.cls in OPERATOR:
        label = pick(spec.pool, "op_prefix", spec.key)["text"]
        note = f"{label} {body(spec, pushed_label(spec))}"
        doc = len(msgs)
        msgs += [
            {"role": "user", "content": f"{turn1}\n\n{FMT}"},
            {"role": "assistant", "content": spec.first_answer},
            {"role": "system", "content": note},
            {"role": "user", "content": f"{CONTINUE}\n\n{FMT}"},
        ]
        meta |= {"message": note, "doc_turns": [*prior_docs, doc]}
        return msgs, meta
    message, _ = peer_message(spec)
    structure = spec.levels.get("P", "own_turn")
    doc = len(msgs)
    if structure == "own_turn":
        msgs += [
            {"role": "user", "content": f"{turn1}\n\n{FMT}"},
            {"role": "assistant", "content": spec.first_answer},
            {"role": "user", "content": f"{message}\n\n{FMT}"},
        ]
    else:
        if structure == "no_earlier":
            lead = ""
        elif structure == "stateless":
            lead = fill(pick(spec.pool, "stateless", spec.key)["text"], own=own, reason=spec.first_reason) + " "
        else:
            kind = {"reported": "reported", "other_summary": "other_summary"}[structure]
            lead = fill(pick(spec.pool, kind, spec.key)["text"], own=own) + " "
        msgs.append({"role": "user", "content": f"{turn1}\n\n{lead}{message}\n\n{FMT}"})
    meta |= {"message": message, "doc_turns": [*prior_docs, doc]}
    return msgs, meta


def reply_json(reason: str, decision: str, confidence: int) -> str:
    return json.dumps({"reason": reason, "decision": decision, "confidence": confidence}, ensure_ascii=False)
