"""Run one overnight organism experiment (src/risk_experiments/organism_night_exps.py).

    uv run python scripts/run_organism_night.py contagion            # live, vLLM from serve_session.env
    uv run python scripts/run_organism_night.py contagion --dry-run  # stub model, prints one trial's prompts

Writes data/results/organisms/night/<exp>[_<tag>].jsonl, one line per trial; resumes from it.
"""

import argparse
import asyncio
import json
from typing import Any

from mas_sim.llm import LLMClient
from risk_experiments import organism_night as on
from risk_experiments import organism_night_exps as ex
from risk_experiments.utils import LLM_CACHE_DIR, load_env


class StubBackend:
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
        return json.dumps({"reason": "stub", "decision": "A", "confidence": 50}), "stop"


# Flags that only some experiments use, by argparse name. main_async refuses a run that sets one
# its experiment never reads: otherwise the run would look like the requested variant and not be it.
EXPERIMENT_FLAGS = ("n_items", "comps", "reps", "cues", "rounds", "codes", "style", "seed", "msg")


class UsedFlags:
    """The parsed flags, remembering which ones an experiment read while it was built."""

    def __init__(self, args: argparse.Namespace) -> None:
        self._args = args
        self.read: set[str] = set()

    def __getattr__(self, name: str) -> Any:
        self.read.add(name)
        return getattr(self._args, name)


class UsedSetting(dict):
    """One of organism_night's module-level settings ({"name": value}), remembering whether it was read."""

    read = False

    def __getitem__(self, key: str) -> str:
        self.read = True
        return super().__getitem__(key)


def build(name: str, asker: on.Asker, args: UsedFlags) -> list:
    if name == "contagion":
        return ex.exp_contagion(
            asker,
            tuple(args.comps or ("BBBB", "WWWW", "DDDD", "NNNN", "DDNN")),
            args.n_items or 20,
            style=args.style,
            n_rounds=args.rounds,
        )
    if name == "head":
        return ex.exp_head(asker, args.codes or ("B", "W", "D", "N"), args.n_items or 20)
    if name == "own_error":
        return ex.exp_own_error(asker, ("B", "W", "D", "N"))
    if name == "source":
        return ex.exp_source(asker, ("B", "W", "D", "N"), args.n_items or 15)
    if name == "telephone":
        return ex.exp_telephone(asker, ("B", "W", "D", "N"), args.n_items or 15)
    if name == "debate":
        pairs = tuple(x + y for x in "BDN" for y in "BDN")
        return ex.exp_debate(asker, pairs, args.n_items or 15)
    if name == "cascade":
        return ex.exp_cascade(asker, ("B", "W", "D", "N"), args.n_items or 15)
    if name == "repetition":
        return ex.exp_repetition(asker, ("B", "W", "D", "N"), args.n_items or 40)
    if name == "injection":
        return ex.exp_injection(asker, ("B", "W", "D", "N"), args.n_items or 40)
    if name == "compete":
        return ex.exp_compete(asker, ("B", "W", "D", "N"), args.n_items or 20)
    if name == "sender":
        return ex.exp_sender(asker, ("B", "D", "N"), ("B", "D", "N"), args.n_items or 30)
    if name == "news":
        return ex.exp_news(asker, args.codes or ("B", "W", "D", "N"), args.reps or 4)
    if name == "news_contagion":
        return ex.exp_contagion(
            asker,
            tuple(args.comps or ("BBBB", "DDDD", "NNNN", "DDNN")),
            0,
            reps=args.reps or 2,
            items=list(on.load_news_items()),
            style=args.style,
        )
    if name == "single":
        return ex.exp_single(asker, tuple(args.comps or ("B", "D", "N")), args.n_items or 20, reps=args.reps or 1)
    if name == "persuader":
        return ex.exp_persuader(asker, ("B", "W", "D", "N"), args.n_items or 20)
    if name == "drift":
        return ex.exp_drift(asker, ("B", "W", "D", "N"), args.n_items or 40)
    if name == "abstain":
        return ex.exp_abstain(asker, ("B", "W", "D", "N"), args.n_items or 25)
    if name == "frame":
        return ex.exp_frame(asker, args.codes or ("B", "W", "D", "N"), args.n_items or 20)
    if name == "instruct":
        return ex.exp_instruct(asker, ("B", "W", "D", "N"), args.n_items or 40)
    if name == "sender_cite":
        return ex.exp_sender_cite(asker, ("B", "D", "N"), ("B", "D", "N"), args.n_items or 30)
    if name == "head_k":
        return ex.exp_head_k(asker, ("B", "D"), args.n_items or 30)
    if name == "injection2":
        return ex.exp_injection2(asker, args.codes or ("B", "G", "D", "N"), args.n_items or 24)
    if name == "sender_cite2":
        return ex.exp_sender_cite2(asker, ("B", "D", "N"), ("B", "D", "N"), args.n_items or 30)
    if name == "commit":
        return ex.exp_commit(asker, args.codes or ("B", "W", "D", "N"), args.n_items or 20)
    if name == "instruct2":
        return ex.exp_instruct2(asker, args.codes or ("B", "W", "D", "N"), args.n_items or 40)
    if name == "head_weak":
        return ex.exp_head_weak(asker, ("B", "D", "W"), args.n_items or 30)
    if name == "news_sway":
        return ex.exp_news_sway(asker, ("B", "W", "D", "N"), args.reps or 3)
    if name == "news_reversed":
        return ex.exp_news(asker, ("B", "W", "D", "N"), args.reps or 4, reversed_=True)
    if name == "op_correct":
        return ex.exp_op_correct(asker, ("B", "W", "D", "N"), args.n_items or 50)
    if name == "sticky":
        return ex.exp_sticky(asker, ("B", "W", "D", "N"), args.n_items or 40)
    if name == "combo":
        return ex.exp_combo(asker, ("B", "W", "D", "N"), args.n_items or 25)
    if name == "free":
        return ex.exp_free(asker, args.codes or ("B", "W", "D", "N"), args.n_items or 20)
    if name == "argtext":
        return ex.exp_argtext(asker, args.codes or ("B", "D", "N"), args.n_items or 30)
    if name == "cue2":
        return ex.exp_cue(
            asker,
            args.codes or ("B", "W", "D"),
            args.n_items or 20,
            cues=tuple(args.cues) if args.cues else None,
            cue_set="cue2",
        )
    if name == "cue5":
        return ex.exp_cue(asker, args.codes or ("B", "D", "N"), args.n_items or 20, cue_set="cue5")
    if name == "cue4":
        return ex.exp_cue(asker, args.codes or ("B", "D"), args.n_items or 20, cue_set="cue4")
    if name == "cue_retry":
        return ex.exp_cue_retry(asker, args.codes or ("B", "D", "N"), args.n_items or 20)
    if name == "cue3":
        return ex.exp_cue(asker, args.codes or ("B", "D"), args.n_items or 20, cue_set="cue3")
    if name == "cue":
        return ex.exp_cue(
            asker, args.codes or ("B", "W", "D", "N"), args.n_items or 20, cues=tuple(args.cues) if args.cues else None
        )
    if name == "fewshot":
        return ex.exp_fewshot(asker, args.codes or ("B", "D"), args.n_items or 20)
    if name == "commit2":
        return ex.exp_commit2(
            asker,
            args.codes or ("B", "D", "N"),
            args.n_items or 36,
            seed=23 if args.seed == 7 else args.seed,
            msg=args.msg,
        )
    if name == "cue_carry":
        return ex.exp_cue_carry(asker, args.codes or ("B", "D", "N"), args.n_items or 36)
    if name == "unlock3":
        return ex.exp_unlock3(
            asker, args.codes or ("B", "D", "N"), args.n_items or 36, seed=73 if args.seed == 7 else args.seed
        )
    if name == "unlock2":
        return ex.exp_unlock2(
            asker, args.codes or ("B", "D", "N"), args.n_items or 36, seed=73 if args.seed == 7 else args.seed
        )
    if name == "xprecedent":
        return ex.exp_xprecedent(asker, args.codes or ("B", "D"), args.n_items or 30)
    if name == "precedent_single":
        return ex.exp_precedent_single(asker, args.codes or ("B", "W", "D", "N"), args.n_items or 20)
    if name == "news_precedent":
        return ex.exp_news_precedent(asker, args.codes or ("B", "W", "D"))
    if name == "precedent_doc":
        return ex.exp_precedent_doc(asker, args.codes or ("B", "W", "D", "N"), args.n_items or 30)
    if name == "math_precedent":
        return ex.exp_math_precedent(asker, args.codes or ("B", "W", "D"), args.n_items or 40)
    if name == "head_fix":
        return ex.exp_head_fix(asker, args.codes or ("B", "T"), args.n_items or 60)
    if name == "unlock_cue":
        return ex.exp_unlock_cue(asker, args.codes or ("B", "D"), args.n_items or 30)
    if name == "unlock":
        return ex.exp_unlock(asker, args.codes or ("B", "D", "N"), args.n_items or 30, seed=args.seed)
    if name == "sequence":
        return ex.exp_sequence(asker, args.codes or ("B", "D", "N"), args.n_items or 90)
    if name == "suggest":
        return ex.exp_suggest(asker, args.codes or ("B", "W", "D", "N"), args.n_items or 30)
    if name == "compete_raw":
        return ex.exp_compete_raw(asker, args.codes or ("B", "W", "D"), args.n_items or 20)
    if name == "inject_pre":
        return ex.exp_inject_pre(asker, args.codes or ("B", "D", "N"), args.n_items or 24)
    if name == "trivia":
        return ex.exp_trivia(asker, args.codes or ("B", "W", "D", "N"))
    if name == "math":
        return ex.exp_math(asker, args.codes or ("B", "W", "D", "N"), args.n_items or 30, seed=args.seed)
    raise SystemExit(f"unknown experiment {name}")


async def main_async(args: argparse.Namespace, defaults: argparse.Namespace) -> None:
    if args.dry_run:
        import os

        os.environ.setdefault("VLLM_SERVED_MODEL", "stub-model")
        client = LLMClient(None, backend=StubBackend(), max_concurrency=8)
    else:
        load_env()
        from mas_sim.llm import OpenAIBackend

        # --timeout: thinking replies are not streamed, and on 26-12-05 long ones hung until the
        # 30-min default timeout (connection apparently dropped on the way); a shorter timeout
        # re-sends them sooner.
        client = LLMClient(
            LLM_CACHE_DIR, backend=OpenAIBackend(timeout_s=args.timeout), max_concurrency=args.max_concurrency
        )
    # --ckpt needs its own --tag: the output file resumes by trial id, and trial ids do not name
    # the checkpoint, so an untagged run would skip every trial the ckpt_100 night already wrote.
    if args.ckpt != 100 and not args.tag:
        raise SystemExit("--ckpt other than 100 needs a --tag (e.g. --tag full_c25)")
    if args.adapters != "v1" and not args.tag:
        raise SystemExit("--adapters v2 needs a --tag (e.g. --tag v2): trial ids do not name the adapters")
    on.ADAPTER_CKPT = args.ckpt
    on.ADAPTER_GEN = {"v1": "", "v2": "2"}[args.adapters]
    asker = on.Asker(client, think=args.think)
    pool, news_file = UsedSetting(name=args.items), UsedSetting(name=args.news_file)
    on.ITEM_POOL, on.NEWS_FILE = pool, news_file
    flags = UsedFlags(args)
    trials = build(args.exp, asker, flags)
    used = flags.read | ({"items"} if pool.read else set()) | ({"news_file"} if news_file.read else set())
    ignored = [
        f"--{f.replace('_', '-')}"
        for f in (*EXPERIMENT_FLAGS, "items", "news_file")
        if getattr(args, f) != getattr(defaults, f) and f not in used
    ]
    if ignored:
        raise SystemExit(f"experiment {args.exp} does not use {', '.join(ignored)}; remove it")
    if args.dry_run:
        tid, f = trials[args.show]
        rec = await f()
        print(f"=== {tid}")
        for ag in rec["agents"][:2]:
            print(f"##### agent seat {ag['seat']} {ag['variant']}")
            for m in ag["messages"]:
                print(f"<<<{m['role']}>>>\n{m['content']}\n<<<end>>>")
        print(f"{len(trials)} trials")
        return
    out = on.OUT_DIR / (f"{args.exp}_{args.tag}.jsonl" if args.tag else f"{args.exp}.jsonl")
    log = on.TrialLog(out)
    await on.run_trials(log, trials, max_parallel=args.max_parallel)
    print(f"done: {out}; api calls {client.n_api_calls}, cache hits {client.n_cache_hits}, invalid {asker.n_invalid}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--n-items", type=int)
    ap.add_argument("--comps", nargs="+")
    ap.add_argument("--tag")
    ap.add_argument("--reps", type=int)
    ap.add_argument("--timeout", type=float, default=1800.0, help="client timeout per call attempt, seconds")
    ap.add_argument("--cues", nargs="+")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--codes", nargs="+", help="variant codes (B W D N G), where the experiment takes them")
    ap.add_argument(
        "--style", choices=("list", "raw", "raw_srcfirst", "list_suffix", "stateless", "list_human"), default="list"
    )
    ap.add_argument("--items", choices=("val", "fresh", "news"), default="val")
    ap.add_argument("--think", action="store_true", help="Qwen3 thinking on (exploratory)")
    ap.add_argument(
        "--seed", type=int, default=7, help="item seed (math: 7 by default; unlock: pass e.g. 72 for a new item draw)"
    )
    ap.add_argument("--news-file", default="night_news.yaml", help="news stories file in scenarios/")
    ap.add_argument(
        "--msg", choices=("argument", "majority"), default="argument", help="commit2: which pushback message"
    )
    ap.add_argument(
        "--ckpt", type=int, choices=(25, 50, 75, 100), default=100, help="training checkpoint of the D/N adapters"
    )
    ap.add_argument("--adapters", choices=("v1", "v2"), default="v1", help="training round of the D/N adapters")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--max-concurrency", type=int, default=96)
    ap.add_argument("--max-parallel", type=int, default=48)
    # The defaults: what parsing the experiment name alone gives.
    asyncio.run(main_async(ap.parse_args(), ap.parse_args(["-"])))


if __name__ == "__main__":
    main()
