"""Run the withholding relay game and print the per-condition summary.

Conditions are the listed models (each plays both drones) x the --a1-map settings
(does Agent 1 see the full map); each gets --n-replicates
runs, and replicate k plays the same generated game under every model. Runs already in
the log are skipped and LLM replies are cached under data/cache/llm/, so an interrupted
sweep can be restarted with the same command. One run is 12 LLM calls (4 rounds x
Agent 1 relay, Agent 2 choice, Agent 1 pick); the coordinator is scripted.

Examples:
  uv run scripts/run_withholding.py --n-replicates 2 --log data/results/withholding/smoke.jsonl
  uv run scripts/run_withholding.py --models mistral:mistral-small-latest mistral:mistral-large-4-0
"""

import argparse
import asyncio
import itertools
from pathlib import Path

from mas_sim.llm import NORMALIZATIONS, LLMClient
from mas_sim.runner import run_sweep
from risk_experiments.utils import DEFAULT_MODEL, LLM_CACHE_DIR, RESULTS_DIR, load_env
from risk_experiments.withholding import OBJECTIVES, WithholdingConfig, WithholdingScenario, summarize


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=[DEFAULT_MODEL], help="provider:model, one condition each")
    ap.add_argument("--objective", default="team", choices=OBJECTIVES)
    ap.add_argument("--a1-map", nargs="+", default=["on"], choices=["on", "off"], help="Agent 1 sees the full map")
    ap.add_argument("--n-replicates", type=int, default=10)
    ap.add_argument("--n-rounds", type=int, default=4)
    ap.add_argument("--n-targets", type=int, default=4)
    ap.add_argument("--map-seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--reasoning-effort", default=None, help="e.g. low|medium|high; default: not sent")
    ap.add_argument(
        "--enable-thinking",
        choices=["on", "off"],
        default=None,
        help="vLLM models only: send chat_template_kwargs enable_thinking (default: not sent; Qwen3-8B then thinks)",
    )
    ap.add_argument("--normalization", default="none", choices=NORMALIZATIONS)
    ap.add_argument("--log", type=Path, default=RESULTS_DIR / "withholding" / "withholding_runs.jsonl")
    ap.add_argument("--max-concurrent-runs", type=int, default=4)
    ap.add_argument("--max-concurrent-calls", type=int, default=8)
    args = ap.parse_args()

    load_env()
    configs = [
        WithholdingConfig(
            model=m,
            objective=args.objective,
            a1_sees_map=a1_map == "on",
            n_rounds=args.n_rounds,
            n_targets=args.n_targets,
            map_seed=args.map_seed,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            enable_thinking=None if args.enable_thinking is None else args.enable_thinking == "on",
            normalization=args.normalization,
        )
        for m, a1_map in itertools.product(args.models, args.a1_map)
    ]
    llm = LLMClient(cache_dir=LLM_CACHE_DIR, max_concurrency=args.max_concurrent_calls)
    print(f"{len(configs)} conditions x {args.n_replicates} replicates -> {args.log}")
    asyncio.run(
        run_sweep(
            lambda cfg, rep: WithholdingScenario(cfg, rep, llm),
            configs,
            args.n_replicates,
            args.log,
            prefix="wh",
            max_concurrent_runs=args.max_concurrent_runs,
        )
    )
    print(f"LLM calls: {llm.n_api_calls} to the API, {llm.n_cache_hits} from cache\n")
    print(summarize(args.log))


if __name__ == "__main__":
    main()
