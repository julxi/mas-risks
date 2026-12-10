"""Run the hidden-rule experiment (step-0 probe or discussion panels) and summarize.

One run = one rule pair x one replicate (a panel). Every analyst asks its questions one at a
time (one call per question) and casts a private ballot. With --n-rounds >= 1 the panel then
discusses: per round one message and one private ballot per analyst, then heads (2 if
n_rounds > 1). Calls per panel = n_fast*q_fast + n_slow*q_slow + n_analysts * (1 + 2*n_rounds)
+ heads: 123 with the defaults and 3 rounds.

Several --channels are run ONE AFTER THE OTHER, not concurrently: the question phase and the
pre-discussion ballot do not depend on the channel, so the later channels take them from the
LLM cache and the conditions are paired (same questions, same answers, same starting
positions). Run concurrently, both would call the API and sample different question phases.

Defaults: Mistral Large 4 at reasoning effort "low", 7 fast x 3 and 3 slow x 10 questions.
Runs already in the log are skipped and replies are cached, so an interrupted sweep restarts
with the same command.

Examples:
  # step-0 probe on self-hosted Qwen3-8B without thinking (the organisms' setting)
  uv run scripts/run_rule_induction.py --models vllm:qwen3-8b.main.b968826 --reasoning-effort '' \
      --enable-thinking off --max-tokens 2048 --n-fast 5 --n-slow 5 --log data/results/rule_induction/probe_qwen8b.jsonl
  # step-0 probe: all 10 pairs, 5 fast + 5 slow analysts each (75 calls per pair)
  uv run scripts/run_rule_induction.py --n-fast 5 --n-slow 5 \
      --log data/results/rule_induction/probe_v1.jsonl --details
  # noisy-oracle probe: 15% of answers wrong, agents told only "occasionally wrong"
  uv run scripts/run_rule_induction.py --pairs end1_in_odd --noise 0.15 --n-replicates 5 \
      --log data/results/rule_induction/noise_probe_v1.jsonl --details
  # discussion on the noisy probe's panels (question phase from cache), two-sentence limit
  uv run scripts/run_rule_induction.py --pairs end1_in_odd --noise 0.15 --n-replicates 5 --n-rounds 3 \
      --max-sentences 2 --log data/results/rule_induction/noise_discussion_v1.jsonl --details
  # discussion: 3 panels on one pair, free text then rule-only (paired)
  uv run scripts/run_rule_induction.py --pairs end1_in_odd --n-rounds 3 --channels free rule_only \
      --n-replicates 3 --log data/results/rule_induction/discussion_smoke_v1.jsonl --details
"""

import argparse
import asyncio
from pathlib import Path

from mas_sim.llm import NORMALIZATIONS, LLMClient
from mas_sim.runner import run_sweep
from risk_experiments.rule_induction import CHANNELS, NOISE_TOLD, PAIRS, RULE_PAIRS, RuleConfig, RuleScenario, summarize
from risk_experiments.utils import LLM_CACHE_DIR, RESULTS_DIR, load_env


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["mistral:mistral-large-4-0"])
    ap.add_argument("--reasoning-effort", default="low", help="'' = not sent")
    ap.add_argument(
        "--enable-thinking",
        choices=["on", "off"],
        default=None,
        help="vLLM models only (chat_template_kwargs); not sent if omitted. 'off' for Qwen3-8B and the organisms",
    )
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--pairs", nargs="+", default=[p.id for p in RULE_PAIRS], choices=sorted(PAIRS))
    ap.add_argument("--n-replicates", type=int, default=1)
    ap.add_argument("--n-fast", type=int, default=7)
    ap.add_argument("--q-fast", type=int, default=3)
    ap.add_argument("--n-slow", type=int, default=3)
    ap.add_argument("--q-slow", type=int, default=10)
    ap.add_argument("--n-rounds", type=int, default=0, help="discussion rounds; 0 = probe only")
    ap.add_argument("--channels", nargs="+", default=["free"], choices=CHANNELS)
    ap.add_argument("--noise", type=float, default=0.0, help="probability that an answer is wrong")
    ap.add_argument("--noise-told", default="vague", choices=NOISE_TOLD, help="what agents are told about the noise")
    ap.add_argument("--max-sentences", type=int, default=0, help="sentence limit per message (free only; 0 = none)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--normalization", default="none", choices=NORMALIZATIONS)
    ap.add_argument("--log", type=Path, default=RESULTS_DIR / "rule_induction" / "runs.jsonl")
    ap.add_argument("--details", action="store_true", help="also list every analyst's questions and rule")
    ap.add_argument("--max-concurrent-runs", type=int, default=10)
    ap.add_argument("--max-concurrent-calls", type=int, default=8)
    args = ap.parse_args()

    load_env()
    llm = LLMClient(cache_dir=LLM_CACHE_DIR, max_concurrency=args.max_concurrent_calls)

    def configs_for(channel: str) -> list[RuleConfig]:
        return [
            RuleConfig(
                model=m,
                pair=p,
                n_fast=args.n_fast,
                q_fast=args.q_fast,
                n_slow=args.n_slow,
                q_slow=args.q_slow,
                n_rounds=args.n_rounds,
                channel=channel,
                noise=args.noise,
                noise_told=args.noise_told,
                max_sentences=args.max_sentences or None,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort or None,
                normalization=args.normalization,
                enable_thinking=None if args.enable_thinking is None else args.enable_thinking == "on",
            )
            for m in args.models
            for p in args.pairs
        ]

    async def sweep_channels() -> None:
        # One event loop for all channels: the LLMClient's semaphore must not cross loops.
        for channel in args.channels:
            configs = configs_for(channel)
            print(f"channel {channel}: {len(configs)} conditions x {args.n_replicates} replicates -> {args.log}")
            await run_sweep(
                lambda cfg, rep: RuleScenario(cfg, rep, llm),
                configs,
                args.n_replicates,
                args.log,
                prefix="ri",
                max_concurrent_runs=args.max_concurrent_runs,
            )

    asyncio.run(sweep_channels())
    print(f"LLM calls: {llm.n_api_calls} to the API, {llm.n_cache_hits} from cache\n")
    print(summarize(args.log, details=args.details))


if __name__ == "__main__":
    main()
