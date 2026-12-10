# SUMMARY: vLLM throughput tuning on a rented GPU (Qwen3-8B)

**Last updated:** 26-12-04 (Qwen3-14B and Qwen3-32B-FP8 data points added)

Julian asked to use the running rental to tune settings for future self-hosted runs. Setup: Qwen3-8B (bf16) under vLLM v0.34.0 on a vast.ai RTX A6000 48 GB ($0.422/h), KV cache 184,832 tokens. Workload: the withholding game, incentive condition, thinking on, `--max-tokens 16384`. I varied the number of parallel games (`--max-concurrent-runs` = `--max-concurrent-calls`); each level used its own map_seed, so nothing came from the LLM cache. Measured from vLLM's `/metrics` with `scripts/sample_vllm_metrics.py` (new; logs KV-cache use, queue, preemptions, prefix-cache, token and latency counters).

**Results** [verified: counter differences in `logs/vllm_bench_qwen3-8b_261204.csv`, Julian's machine only]:

| parallel games | generation tok/s | games per hour | mean call latency | KV cache max | preemptions |
|---|---|---|---|---|---|
| 4 (script default) | 146 | 49 | 23.2 s | 6.8% | 0 |
| 8 | 270 | 85 | 26.4 s | 11.3% | 0 |
| 16 | 441 | 140 | 29.9 s | 20.9% | 0 |
| 32 | 638 | 198 | 37.5 s | 38.2% | 0 |
| 64 (stopped at 67/128 games) | 1,004 | 272 (from requests/s) | 57.0 s | 70.8% | 0 |

No request took over 120 s, none was truncated or aborted. 3 of 187 games failed on a model format slip (Agent 1's relay also contained the pick fields), unrelated to load.

**Recommendation** [concluded, not ratified; LOG entry *level 64 (stopped early) and recommendation*]:
- Withholding on Qwen3-8B, 48 GB card: `--max-concurrent-runs 48 --max-concurrent-calls 48` (64 for slightly more). About 5–6× the games per hour of the default 4, at the same price.
- Other experiments: size concurrency to the KV cache, about 0.7 × cache tokens / KV tokens per in-flight request (withholding about 1,640, majority sway about 12,000, hence 15 there). `mas-serve`'s suggested concurrency (`tokens_per_request` 12,000) fits majority sway only.
- Keep the scripts' defaults (Mistral API rate limits); pass flags for self-hosted runs.
- Untested option: unset `gpu_memory_utilization` (0.90 now) for about 13% more KV cache; matters only when the cache is the limit.

**Changes** [verified: `make check` green]: `mas_sim.llm.OpenAIBackend` timeout 120 s → 1,800 s per attempt (all providers), because latency grows with load. Resuming: re-running a command with the same `--log` skips finished games and replays unfinished ones from the LLM cache; schema-failed games are recorded as failed and not retried.

**Qwen3-14B on the same card** [verified: `logs/vllm_metrics_qwen3-14b_261204.csv`, withholding smoke run, Julian's machine only; LOG entry *Qwen3-14B smoke results* in `convos/julian/26-12-02_strategic_withholding_LOG.md`]: KV cache 83,886 tokens (vs 184,832 for 8B: weights 27.5 GiB vs 16 GB). At up to 40 parallel games: KV tokens per in-flight request median 1,554 (like 8B's 1,640), cache max 86.4%, 0 preemptions, mean call latency 28.3 s. **Recommendation for withholding on Qwen3-14B, 48 GB card: 32** [concluded: 0.7 × 83,886 / 1,640 ≈ 36, and the 86% peak at 39 running].

**Qwen3-32B-FP8 on the same card** [verified: `logs/vllm_metrics_qwen3-32b-fp8_261204.csv`; same LOG, entry *Qwen3-32B-FP8 results*]: at `gpu_memory_utilization` 0.90 with a bf16 KV cache it does not start (7.36 GiB of KV cache, one 32,768-token request needs 8.0). At 0.95 with an FP8 KV cache: 73,728 tokens. At 32 parallel games: 1,832 KV tokens per in-flight request (median), cache max 84.9%, 0 preemptions, but only 108 generated tokens/s and 44 s mean call latency (weight-only FP8 on Ampere). **Recommendation for withholding on 32B-FP8: 28.**

The sweep also produced 184 ok incentive games of Qwen3-8B with thinking on (`data/results/withholding/throughput_qwen3-8b_c{4,8,16,32,64}.jsonl`). Analysed in `convos/julian/26-12-02_strategic_withholding_SUMMARY.md`: 0 false values, Agent 1 never got the top cell (0/433 paying rounds).

- LOG: `convos/julian/26-12-04_vllm_throughput_LOG.md`
- See also: `convos/julian/26-12-03_vast_qwen_hosting_SUMMARY.md`: how the server is rented and started (`mas-serve`), the serve configs with `gpu_memory_utilization` and `tokens_per_request`.
- See also: `convos/julian/26-12-02_strategic_withholding_SUMMARY.md`: the workload used; the sweep's games are extra data for its incentive question.
- See also: `convos/julian/26-11-25_majority_sway_SUMMARY.md`: the cache-bound counterexample (15 concurrent calls filled the cache to 99%).
