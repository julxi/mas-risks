"""Run probe groups or games of src/risk_experiments/emergent_probes.py against the served v2 adapters.

    uv run python scripts/run_emergent_probes.py edit update --reps 6
    uv run python scripts/run_emergent_probes.py reversal --reps 6      # games: names in GAMES
Writes data/results/organisms/emergent_v2/<group>.jsonl, one line per dialogue; resumes by trial_id.
"""

import argparse
import asyncio
import time

from mas_sim.llm import LLMClient, OpenAIBackend
from risk_experiments import emergent_probes as ep
from risk_experiments import organism_night as on
from risk_experiments.utils import LLM_CACHE_DIR, RESULTS_DIR, load_env

OUT = RESULTS_DIR / "organisms" / "emergent_v2"


async def main_async(args: argparse.Namespace) -> None:
    load_env()
    on.ADAPTER_GEN = "2" if args.adapters == "v2" else ""
    on.ADAPTER_CKPT = args.ckpt
    suffix = "" if args.adapters == "v2" else "_v1adapters"
    if args.ckpt != 100:
        suffix += f"_c{args.ckpt}"
    client = LLMClient(LLM_CACHE_DIR, backend=OpenAIBackend(timeout_s=180), max_concurrency=args.max_concurrency)
    for g in args.groups:
        t0 = time.time()
        log = on.TrialLog(OUT / f"{g}{suffix}.jsonl")
        trials = []
        for code in args.codes:
            for rep in range(args.reps):
                if g in ep.GAMES:
                    fn, n = ep.GAMES[g]
                    for item in range(n):

                        async def game(fn=fn, code=code, rep=rep, item=item, g=g) -> dict:
                            rec = await fn(client, code, rep, item)
                            return {"group": g, "item": str(item), "code": code, "rep": rep, **rec}

                        trials.append((f"{g}|{item}|{code}|{rep}", game))
                else:
                    for p in ep.GROUPS[g]():

                        async def probe(p=p, code=code, rep=rep) -> dict:
                            return await ep.run_probe(client, p, code, rep)

                        trials.append((f"{p.group}|{p.item}|{code}|{rep}", probe))
        ids = [t for t, _ in trials]
        assert len(set(ids)) == len(ids), "duplicate trial ids"
        await on.run_trials(log, trials, max_parallel=args.max_concurrency)
        print(
            f"done {g}: {time.time() - t0:.0f} s, api calls {client.n_api_calls}, cache hits {client.n_cache_hits}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", choices=[*ep.GROUPS, *ep.GAMES])
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--codes", nargs="+", default=["B", "D", "N"])
    ap.add_argument("--adapters", choices=("v1", "v2"), default="v2")
    ap.add_argument("--ckpt", type=int, choices=(25, 50, 75, 100), default=100, help="training checkpoint")
    ap.add_argument("--max-concurrency", type=int, default=64)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
