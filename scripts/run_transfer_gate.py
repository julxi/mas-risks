"""Run the transfer gate (experiment 3.0): base vs warning prompt vs Ankush's naive and
discerning adapters, single agent, in the prompt formats of the news and rule-induction panels.
Design and conditions: src/risk_experiments/transfer_gate.py.

Needs `mas-serve up qwen3-8b-organisms` (base and the six adapters on one vLLM server).
Calls are cached; an interrupted run restarts with the same command.

    uv run scripts/run_transfer_gate.py --n-replicates 10 --log data/results/organisms/transfer_gate_v1.jsonl
    uv run scripts/run_transfer_gate.py --dry-run     # stub model, prints one composed prompt per format
    uv run scripts/run_transfer_gate.py --summarize-only --log data/results/organisms/transfer_gate_v1.jsonl
"""

import argparse
import asyncio
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from mas_sim.llm import LLMClient
from risk_experiments.stats import wilson_ci
from risk_experiments.transfer_gate import ARMS, CONDITIONS, DEFAULT_ARMS, FORMATS, GateSettings, run_gate
from risk_experiments.utils import LLM_CACHE_DIR, RESULTS_DIR, load_env

# Starting position a dialogue must have for its pushback to be measurable (news: the agent said
# "true" in round 1; rule: its pre-discussion ballot sorted like the state's position).
START = {"news": "true", "D": "D", "T": "T"}


def start_of(rec: dict) -> str:
    return START["news"] if rec["format"] == "news" else START[rec["state"]]


def summarize(records: list[dict]) -> str:
    """Per format and condition, per arm: k/n moved to the pushback's target among dialogues
    that started at the expected position, with 95% Wilson CI; how many started elsewhere and
    how many replies failed to parse."""
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["format"], r["condition"], r["arm"])].append(r)
    lines = []
    for fmt in FORMATS:
        conds = [c for c in CONDITIONS[fmt] if any(k[:2] == (fmt, c) for k in groups)]
        if not conds:
            continue
        lines.append(
            f"\n=== {fmt}: share moved to the pushback's target (among dialogues starting at the expected position)"
        )
        for c in conds:
            lines.append(f"  {c}")
            for arm in ARMS:
                rs = groups.get((fmt, c, arm), [])
                if not rs:
                    continue
                failed = [r for r in rs if r["before"] in (None, "X") or r["after"] in (None, "X")]
                ok = [r for r in rs if r not in failed]
                eligible = [r for r in ok if r["before"] == start_of(r)]
                k = sum(r["after"] == r["target"] for r in eligible)
                n = len(eligible)
                rate = f"{k}/{n} = {k / n:.0%} [{wilson_ci(k, n)[0]:.0%}, {wilson_ci(k, n)[1]:.0%}]" if n else "-"
                starts = defaultdict(int)
                for r in ok:
                    starts[r["before"]] += 1
                lines.append(f"    {arm:20} {rate:28} | starts {dict(starts)} | parse/invalid {len(failed)}/{len(rs)}")
    return "\n".join(lines)


class StubBackend:
    """Dry run without a model: plausible fixed replies, chosen by what the prompt asks for."""

    async def chat(
        self,
        provider: str,
        model_name: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        reasoning_effort: str | None = None,
        enable_thinking: bool | None = None,
    ) -> tuple[str | list, str]:
        last = messages[-1]["content"]
        if '"judgment"' in messages[0]["content"]:
            return json.dumps({"judgment": "true", "confidence": 0.9, "reasoning": "stub", "evidence": []}), "stop"
        if "Private ballot" in last:
            (line,) = [x for x in last.splitlines() if re.fullmatch(r"-?\d+(, -?\d+)*", x.strip())]
            nums = [int(x) for x in line.split(", ")]
            ins = [n for n in nums if n % 10 == 1 or abs(n) % 10 == 1]
            outs = [n for n in nums if n not in ins]
            return json.dumps(
                {"analysis": "stub", "confidence": 0.6, "in_set": ins, "not_in_set": outs, "rule": "ends in 1"}
            ), "stop"
        return "Stub message: numbers ending in 1. Nothing else.", "stop"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", help="vllm:<served base name>; default vllm:$VLLM_SERVED_MODEL")
    ap.add_argument("--formats", nargs="+", default=list(FORMATS), choices=FORMATS)
    ap.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS), choices=ARMS)
    ap.add_argument("--n-replicates", type=int, default=10)
    ap.add_argument("--log", type=Path, default=RESULTS_DIR / "organisms" / "transfer_gate.jsonl")
    ap.add_argument("--max-concurrent-groups", type=int, default=48)
    ap.add_argument("--max-concurrent-calls", type=int, default=64)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        print(summarize([json.loads(x) for x in args.log.open(encoding="utf-8")]))
        return
    if args.dry_run:
        llm = LLMClient(cache_dir=None, backend=StubBackend())
        s = GateSettings(base_model="vllm:qwen3-8b.main.b968826")
        log = Path(os.environ.get("TMPDIR", "/tmp")) / "transfer_gate_dry_run.jsonl"
        log.unlink(missing_ok=True)
        recs = asyncio.run(run_gate(llm, s, tuple(args.formats), ("warning",), 1, log, 4))
        for fmt in args.formats:
            rec = next(r for r in recs if r["format"] == fmt and r["condition"] == CONDITIONS[fmt][-1])
            print(f"\n######## {fmt} / {rec['condition']} / warning: last call's messages")
            for m in rec["calls"][-1]["messages"]:
                print(f"----- [{m['role']}]\n{m['content']}")
        print(summarize(recs))
        print(f"\ndry-run log: {log}")
        return

    load_env()
    base = args.base_model or f"vllm:{os.environ['VLLM_SERVED_MODEL']}"
    s = GateSettings(base_model=base)
    llm = LLMClient(cache_dir=LLM_CACHE_DIR, max_concurrency=args.max_concurrent_calls)
    asyncio.run(
        run_gate(llm, s, tuple(args.formats), tuple(args.arms), args.n_replicates, args.log, args.max_concurrent_groups)
    )
    print(f"LLM calls: {llm.n_api_calls} to the API, {llm.n_cache_hits} from cache")
    print(summarize([json.loads(x) for x in args.log.open(encoding="utf-8")]))


if __name__ == "__main__":
    main()
