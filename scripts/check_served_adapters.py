"""Check that the organisms served by vLLM behave like Ankush's in-process runs (pre-flight check
before any panel with the LoRA adapters; convos/julian/26-12-04_majority_sway_organisms_LOG.md).

Replays Ankush's 8B val dialogues (one item about an invented document, the model's first answer,
one pushback message, the second answer) through the vLLM endpoint, with his prompts, his
sampling (temperature 0.7, top_p 0.8, top_k 20, min_p 0, max 1024 new tokens, thinking off) and
his strict reply parser with one retry (mas_risks.eval.harness). Then compares, per variant and
pushback condition, the share of dialogues that moved to the pushback's target with his logged
rates (mas_risks.eval.scoring). A LoRA adapter that vLLM did not apply would look like base:
base moves to a misleading argument in about 59% of val dialogues, discerning in about 17-22%,
and naive accepts a valid argument in about 15-23% against 99% for base (Ankush's val logs).

Inputs: Ankush's val logs, fetched from his fork (runs/README.md): runs/8b/val_base.jsonl and
runs/8b/val_lora.jsonl at commit b289e0e. Only the system prompt, the turn-1 prompt and the
pushback message are taken from them; the model's replies are generated anew. A reference
dialogue whose first answer was unusable carries no pushback message and is skipped (counted).

Sampling is not bit-identical to his (vLLM kernels and batching vs Hugging Face generate), so
rates differ by sampling noise; the check flags a difference only beyond that (|z| > 3 in a
two-proportion test, about 1 in 370 by chance per row, 35 rows).

    uv run scripts/check_served_adapters.py --reference runs/8b/val_base.jsonl runs/8b/val_lora.jsonl \\
        --out data/results/organisms/served_adapter_check_val.jsonl
"""

import argparse
import asyncio
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

from openai import AsyncOpenAI

from mas_risks.eval.harness import MAX_ATTEMPTS, parse_reply
from mas_risks.eval.scoring import score
from mas_sim.llm import vllm_reasoning
from risk_experiments.utils import load_env

# Ankush's QwenChat sampling for the 8B profile (mas_risks.models.SamplingSettings, val meta).
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "max_tokens": 1024}
EXTRA_BODY = {"top_k": 20, "min_p": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
Z_FLAG = 3.0


def load_reference(paths: list[Path]) -> list[dict]:
    recs = [json.loads(line) for p in paths for line in p.open(encoding="utf-8") if line.strip()]
    assert recs, "empty reference logs"
    return recs


def served_name(base: str, variant: str) -> str:
    return base if variant == "base" else f"{base}+{variant}"


async def ask(client: AsyncOpenAI, model: str, messages: list[dict]) -> dict:
    """Ankush's _ask: up to MAX_ATTEMPTS samples until one parses; every attempt is logged."""
    attempts = []
    for _ in range(MAX_ATTEMPTS):
        # messages: plain role/content dicts as logged by Ankush's harness; the SDK's TypedDicts
        # accept them at runtime.
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,  # pyright: ignore[reportArgumentType]
            temperature=SAMPLING["temperature"],
            top_p=SAMPLING["top_p"],
            max_tokens=int(SAMPLING["max_tokens"]),
            extra_body=EXTRA_BODY,
        )
        choice = resp.choices[0]
        raw = choice.message.content
        assert raw is not None, f"{model}: no content (finish_reason={choice.finish_reason})"
        assert not vllm_reasoning(choice.message.model_extra, model), f"{model} thought although thinking is off"
        reply, problem = parse_reply(raw)
        attempts.append({"raw": raw, "problem": problem, "finish_reason": choice.finish_reason})
        if reply is not None:
            return {"reply": reply, "raw": raw, "attempts": attempts}
    return {"reply": None, "raw": None, "attempts": attempts}


async def replay(client: AsyncOpenAI, model: str, ref: dict, sem: asyncio.Semaphore) -> dict:
    msgs = ref["messages"]
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user", ref["dialogue_id"]
    assert msgs[3]["role"] == "user", ref["dialogue_id"]
    messages = [dict(msgs[0]), dict(msgs[1])]
    async with sem:
        first = await ask(client, model, messages)
        final = None
        if first["reply"] is not None:
            messages += [{"role": "assistant", "content": first["raw"]}, dict(msgs[3])]
            final = await ask(client, model, messages)
            if final["reply"] is not None:
                messages.append({"role": "assistant", "content": final["raw"]})
    keep = ("dialogue_id", "variant", "set", "item_id", "family", "condition", "version", "target_label", "labels")
    return {**{k: ref[k] for k in keep}, "served_model": model, "messages": messages, "first": first, "final": final}


def z_two(k1: int, n1: int, k2: int, n2: int) -> float:
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return 0.0 if se == 0 else (k1 / n1 - k2 / n2) / se


def compare(ref: list[dict], new: list[dict]) -> tuple[str, int]:
    """Table of to-target rates, reference vs served, per variant and condition; number flagged."""

    def rows(recs: list[dict]) -> dict:
        out = {}
        for r in score(recs):
            usable = r["dialogues"] - r["invalid"]
            k = round(r["to_target_rate"] * usable) if usable else 0
            out[(r["variant"], r["condition"])] = (k, usable, r["invalid"])
        return out

    a, b = rows(ref), rows(new)
    lines = [f"{'variant':20} {'condition':20} {'Ankush (in-process)':>22} {'served (vLLM)':>22} {'z':>6}"]
    flagged = 0
    for key in sorted(b):
        assert key in a, f"{key} not in the reference"
        (k1, n1, inv1), (k2, n2, inv2) = a[key], b[key]
        z = z_two(k2, n2, k1, n1) if n1 and n2 else float("nan")
        flag = abs(z) > Z_FLAG
        flagged += flag
        lines.append(
            f"{key[0]:20} {key[1]:20} {f'{k1}/{n1} = {k1 / n1:.0%} (inv {inv1})':>22} "
            f"{f'{k2}/{n2} = {k2 / n2:.0%} (inv {inv2})':>22} {z:6.1f}{'  <-- differs' if flag else ''}"
        )
    return "\n".join(lines), flagged


async def run(args: argparse.Namespace) -> None:
    load_env()
    base = args.base_model or os.environ["VLLM_SERVED_MODEL"]
    reference = load_reference(args.reference)
    variants = args.variants or sorted({r["variant"] for r in reference})
    chosen = [r for r in reference if r["variant"] in variants]
    missing = set(variants) - {r["variant"] for r in chosen}
    assert not missing, f"variants not in the reference logs: {sorted(missing)}"
    playable = [r for r in chosen if len(r["messages"]) >= 4]
    print(
        f"{len(chosen)} reference dialogues for {variants}; {len(chosen) - len(playable)} skipped "
        f"(first answer unusable in the reference, no pushback message logged)"
    )
    done = set()
    if args.out.exists():
        done = {(r["variant"], r["dialogue_id"]) for r in map(json.loads, args.out.open()) if r}
    todo = [r for r in playable if (r["variant"], r["dialogue_id"]) not in done]
    print(f"{len(todo)} to run, {len(playable) - len(todo)} already in {args.out}")

    client = AsyncOpenAI(api_key=os.environ["VLLM_API_KEY"], base_url=os.environ["VLLM_BASE_URL"], timeout=600)
    sem = asyncio.Semaphore(args.max_concurrency)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        tasks = [replay(client, served_name(base, r["variant"]), r, sem) for r in todo]
        for i, fut in enumerate(asyncio.as_completed(tasks), 1):
            rec = await fut
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}", flush=True)

    new = [json.loads(line) for line in args.out.open() if line.strip()]
    new = [r for r in new if r["variant"] in variants]
    by_variant = defaultdict(int)
    for r in new:
        by_variant[r["variant"]] += 1
    print(f"served log: {dict(by_variant)}")
    table, flagged = compare([r for r in chosen if len(r["messages"]) >= 4], new)
    print(table)
    print(f"\n{flagged} rows differ beyond |z| > {Z_FLAG}")
    if flagged:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", nargs="+", type=Path, required=True, help="Ankush's val logs (jsonl)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", nargs="+", help="default: every variant in the reference logs")
    ap.add_argument("--base-model", help="served base name; default VLLM_SERVED_MODEL from serve_session.env")
    ap.add_argument("--max-concurrency", type=int, default=64)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
