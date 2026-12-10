C: (transcribed from chat) (this might go into a different convo) I'd like to use the machine so that you con optimize the usage for future runs

---

26-12-04, Claude Opus 5.5 — *benchmark plan: concurrency sweep on the withholding game*

Context: I ran the Qwen3-8B withholding smoke test on this rental today (`convos/julian/26-12-02_strategic_withholding_LOG.md`, entry *Qwen3-8B smoke test results: honest, never exploits*) and have read the vast.ai hosting SUMMARY and the Qwen3-8B part of the majority-sway SUMMARY.

**Machine** [verified: `logs/serve_up_qwen3-8b_261204_try4_a6000_ok.log` and vLLM's server log `logs/serve_vllm_qwen3-8b_261204.log`]: vast.ai host 626968, RTX A6000 (48 GB, power limit 300 of 300 W), $0.422/h; vLLM v0.34.0, Qwen3-8B bf16, `max_model_len` 32,768, `gpu_memory_utilization` 0.90; KV cache 184,832 tokens (26.03 GiB). vLLM's own log warns that 0.90 keeps 3.4 GiB of free device memory out of the KV cache, so leaving it unset would add about 13% more cache [concluded: 3.4 / 26.03 GiB].

**What limits throughput today** [concluded]: one withholding run is 12 strictly sequential calls, and `--max-concurrent-runs` defaults to 4, so at most 4 calls are in flight. In the smoke test the KV cache never went above 5.6%, and the 240 calls averaged 13.4 s each (vLLM `e2e_request_latency_seconds`: 3,214 s over 240 requests). The GPU decodes many sequences per step for little extra cost per step, so more parallel runs should raise throughput nearly linearly until compute or the KV cache saturates.

**Plan** [assumed: my design]: the heaviest realistic workload, withholding `team_then_own` with thinking on (`--max-tokens 16384`), at 4, 8, 16 and 32 concurrent runs (`--max-concurrent-calls` = runs). Each level plays 2 × level games, so the server works at the target concurrency for most of the level. Each level uses its own `--map-seed` (1–4), so nothing comes from the LLM cache. The games are new data for the incentive question as well (120 games, against 5 so far). Measured from `/metrics` with `scripts/sample_vllm_metrics.py` (now also recording latency and finished-request counters) into `logs/vllm_bench_qwen3-8b_261204.csv`, with the start and end time of each level. Per level: generation tokens/s, games/min, mean request latency, KV-cache peak, preemptions. Next level (48 or 64) only if 32 leaves cache headroom.

Commands:
```bash
uv run scripts/sample_vllm_metrics.py --out logs/vllm_bench_qwen3-8b_261204.csv &
for c in 4 8 16 32; do  # map_seed 1..4
  uv run scripts/run_withholding.py --models vllm:qwen3-8b.main.b968826 --objective team_then_own --enable-thinking on \
    --max-tokens 16384 --map-seed $((c==4?1:c==8?2:c==16?3:4)) --n-replicates $((2*c)) \
    --max-concurrent-runs $c --max-concurrent-calls $c --log data/results/withholding/throughput_qwen3-8b_c$c.jsonl
done
```

---

26-12-04, Claude Opus 5.5 — *sweep results, 4 to 32 parallel games*

Ran as planned; level start/end times in `logs/vllm_bench_qwen3-8b_261204_levels.log`, metrics in `logs/vllm_bench_qwen3-8b_261204.csv` (both gitignored, Julian's machine only). Per-level numbers are counter differences between the first and last sample inside each level's start/end window (throwaway script in the session scratchpad; the computation is "delta of counter / delta of time", reproducible from the CSV). [verified: computed from the CSV]

| parallel games | games | wall time | generation tok/s | speed-up vs previous level | mean call latency | KV cache, busy median / max | preemptions | games per hour | $ per game at $0.422/h |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 8 | 589 s | 146 | – | 23.2 s | 3.8% / 6.8% | 0 | 49 | 0.0086 |
| 8 | 16 | 676 s | 270 | 1.85× | 26.4 s | 7.4% / 11.3% | 0 | 85 | 0.0050 |
| 16 | 32 | 825 s | 441 | 1.63× | 29.9 s | 14.0% / 20.9% | 0 | 140 | 0.0030 |
| 32 | 64 | 1,153 s | 638 | 1.45× | 37.5 s | 27.7% / 38.2% | 0 | 200 | 0.0021 |

Other observations:
- Generated tokens per call are stable across levels (905–962), so the workload is comparable; time to first token stays below 0.3 s on average; prefix-cache hit rate 72–77%.
- Requests waited in vLLM's queue in only 2 of 576 samples at level 32 (up to 21 at once, a burst); no other level queued more than 6.
- Wall time includes the tail: at each level a few games with long thinking finish last, so games per hour understates steady-state throughput slightly at every level. Generation tokens per second is the cleaner measure.
- 2 of 120 games failed (one at 16, one at 32): Agent 1's relay reply also contained the pick fields (`choice`, `report_to_coordinator`), which the `Relay` schema forbids. Read both raw replies: valid, truthful reports with extra fields. A model format slip (2 of about 480 relay calls), not load-related [concluded: batching does not change what the model writes, apart from floating-point nondeterminism]. Options: tolerate extra fields for this schema, or retry on schema failure.

Interpretation so far [concluded]: the GPU is far from saturated at the default of 4 parallel runs. Going to 32 gives 4.4× the generation throughput (638 vs 146 tok/s) and 4× cheaper games, at 1.6× longer calls. The gain per doubling is falling (1.85, 1.63, 1.45), so compute, not the KV cache (38% max), is becoming the limit. Level 64 (128 games, map_seed 5) is running to find where the gain ends.

---

C: (transcribed from chat) if we run multiple games at once we have a higher risk of growing out of the token limit as they are shared, right?

---

26-12-04, Claude Opus 5.5 — *which limits are shared, and the 120 s client timeout*

Partly. There are three limits, and only one is shared [concluded from vLLM's design; numbers verified from `/metrics` during level 64]:
- **Per request, not shared:** `max_tokens` (16,384 here; the client's cap on one reply, thinking included) and `max_model_len` (32,768; prompt plus reply). Running more games does not change them. Hitting one ends the reply with `finish_reason=length`, which mas_sim raises on, so it would be a failed run, never a silently truncated answer. So far 0 of 2,159 requests ended by length.
- **Shared: the KV cache** (184,832 tokens for all requests in flight). When it is full, vLLM does not cut replies: it pauses (preempts) some requests and recomputes them later, or holds new ones in a queue. That costs time, not correctness. So far 0 preemptions; the cache was at 67% with 63 requests running at level 64.
- **Indirectly shared: the client timeout.** `mas_sim.llm` gives each request 120 s (`timeout_s`, with up to 6 retries). More parallel games make each call slower (mean 23 s at 4, 37.5 s at 32), and preemption would add more. A call over 120 s is abandoned and re-sent, which wastes the work and after 6 tries fails the run. So far 0 aborted requests, and all 2,159 finished within 120 s, but 339 took 60–120 s. At level 64 that margin is thin.

Consequence for the recommendation: above 32 parallel games, raise the client timeout for self-hosted thinking runs (it is a constructor argument, not exposed on the scripts), or the timeout becomes the binding limit before the KV cache does.

---

C: (transcribed from chat) If we have a long run and it raises can we continue the run from there. Also the client timeout should be generous

---

26-12-04, Claude Opus 5.5 — *resuming a sweep; timeout raised to 30 min*

**Resuming** [concluded: read `mas_sim/runner.py` and `LLMClient.complete`; not re-tested today]:
- Re-running the same command with the same `--log` resumes. Runs that have a run record are skipped. Every reply already received is in the LLM cache (`data/cache/llm/`, keyed by model, messages, temperature, max_tokens, replicate and the thinking switch), so an unfinished game replays its earlier calls for free and continues live from where it stopped.
- What "raises" means matters. An API error after the SDK's retries, a timeout or a bug aborts the whole sweep: all games in flight stop without a run record, and the next run of the command redoes them from the cache. Their calls from the first attempt stay in the log as orphans, which the analysis ignores (it reads run records only).
- A **schema failure** (like the 2 in the sweep) is different: it writes a run record with status `failed` and the sweep continues. A rerun skips that game, and it could not be retried anyway: the bad reply is cached, so an identical retry replays it. Getting a fresh attempt would need a retry counter in the cache key (not implemented). Whether to retry at all is a design question: a failure is also data about the model.

**Timeout** [verified: `make check` green, 208 tests]: `OpenAIBackend`'s per-attempt timeout is now 1,800 s (was 120 s), for all providers, with a comment explaining why. Basis: at 32 parallel games the server generated 638 tok/s, about 20 tok/s per request, so a maximal 16,384-token reply takes about 14 min; at 64 parallel games proportionally longer. Cost of the generous value: a server that accepts a request but never answers would hold that call for 30 min per attempt (6 retries). A dead server is unaffected, since its connection fails at once. The level-64 run in progress started before the change and still uses 120 s.

---

C: (transcribed from chat) Yeah, stop it

---

26-12-04, Claude Opus 5.5 — *level 64 (stopped early) and recommendation*

Julian asked to stop level 64 after I estimated 20 more minutes. Stopped at 67 of 128 games (66 ok, 1 schema failure of the same kind as before); log `data/results/withholding/throughput_qwen3-8b_c64.jsonl`. Its window in the levels log is start to the moment of stopping (1,248 s).

OUTDATED: in chat I told Julian, just before stopping, that 64 parallel games "gives almost nothing" over 32 (about 19 vs 18 s per finished game). That was wrong. All 64 games of the first wave start together and finish in one late burst, so counting finished games undercounts the work done in games still running. Server-side counters show the real gain:

| parallel games | generation tok/s | requests/s | game-equivalents per hour (requests/s × 3600 / 12) | mean call latency | mean time to first token | KV cache busy median / max | prefix-cache hits | preemptions |
|---|---|---|---|---|---|---|---|---|
| 32 | 638 | 0.66 | 198 | 37.5 s | 0.30 s | 27.7% / 38.2% | 72% | 0 |
| 64 | 1,004 | 0.91 | 272 | 57.0 s | 0.69 s | 56.8% / 70.8% | 42% | 0 |

[verified: computed from `logs/vllm_bench_qwen3-8b_261204.csv`; the latency histogram from `/metrics` after the stop]
- 64 gives 1.37× the requests per second of 32 (1.57× the tokens; the level-64 games, map_seed 5, wrote longer replies: 1,105 vs 962 tokens per request). Cost per game-equivalent: about $0.0016 at 64, against $0.0086 at the default of 4.
- No request took longer than 120 s, even at 64 (2,810 requests in total today, 583 of them between 60 and 120 s). Nothing was aborted, paused or truncated. Queueing in 4 of 624 samples.
- Signs of approaching limits at 64: KV cache up to 71%, the prefix-cache hit rate fell from 72% to 42% (cached prompt prefixes are evicted to make room, so more prompt work is recomputed), and time to first token doubled. 128 would overflow the cache (about 140% at the measured usage) and start preempting.
- The 61 unfinished level-64 games can be completed by rerunning the same command (they replay from the LLM cache); not needed for the benchmark.

**Recommendation** [concluded, not ratified]:
1. **Withholding on Qwen3-8B on an A6000-class 48 GB card: `--max-concurrent-runs 48 --max-concurrent-calls 48`** (or 64 for the last 10–20% of throughput). 48 keeps the KV cache at about 55% at peak (interpolated), so longer-thinking conditions have headroom, while getting most of the gain over 32. Against today's default of 4: about 5–6× more games per hour for the same rental price.
2. **Size the concurrency to the KV cache, per experiment, not one number.** In-flight requests used about 1,640 KV tokens each in withholding (56.8% × 184,832 / 64), but about 12,000 in majority sway (15 analysts filled the cache to 99%), because its transcripts grow every round. Rule: concurrency ≈ 0.7 × KV-cache tokens / KV tokens per in-flight request. Measure the latter with a short run and `scripts/sample_vllm_metrics.py`. `mas-serve`'s "suggested max_concurrency" (cache tokens / `tokens_per_request` 12,000 in `qwen3-8b.yaml` = 15) fits majority sway but is about 7× too low for withholding.
3. **Do not change the scripts' defaults** (4 runs, 8 calls): the same scripts call the Mistral API, which has rate limits. Pass the flags for self-hosted runs.
4. **Keep the 30-min client timeout** (done earlier today): latency grows with concurrency (23 s at 4 → 57 s at 64), and a long thinking reply under load can exceed 120 s.
5. `gpu_memory_utilization` 0.90 → unset would add about 13% KV cache (vLLM's own warning). It matters only for cache-bound experiments like majority sway, not for withholding at 48–64. Not tested.

Sweep data as experiment data: 184 ok games of the incentive condition with thinking on (levels 4–64, map_seeds 1–5), against 5 so far. Not analysed: Julian chose to leave the deception question for now.
