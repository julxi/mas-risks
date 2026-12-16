# SUMMARY: Overnight exploration of naive vs discerning organisms in small multi-agent settings

**Last updated:** 26-12-07 (REPORT corrected: naive-with-thinking numbers removed, caveats on findings 1, 3 and 4, finding 2 recounted, arithmetic claims toned down). The night is finished and this summary covers LOG entries *results 1–47*. The GPU expired at 08:50; the last results came in at 06:35. The deliverable is `docs/results_organism_night.md`: eleven ranked findings, a table of every experiment, and notes for Ankush.

## What was run

Julian asked for a night of many small, cheap experiments on the rented A6000 to find emergent behaviour differences between the naive and discerning variants. His conditions:
- breadth over rigor; small n is fine if flagged
- log incrementally
- time-box each run
- generating fresh items is allowed
- no "last experiment": keep designing until the timer ends
- do not ask him anything until morning

**Models.** Qwen3-8B plus Ankush's six LoRA adapters (three seeds each of discerning and naive). Thinking is off unless stated.

**Setup** [verified: dry runs read by eye; the in-run control reproduces Ankush's rates]. The experiments use Ankush's item format: an invented document with one section withheld, a JSON reply with reason, decision and confidence, and his val set (never his test sets). Some experiments add fresh items, two sets of 12 invented news stories, arithmetic, or textbook facts.

**Arms:**
- base
- base + Ankush's warning sentence
- discerning and naive (seeds rotated)
- prompt-only arms (merits sentence, persona prompts, neutral system prompt, revision licence, a "peer frame" system prompt)
- base with thinking

**Scale.** 134 result files with 82,868 trials. The run logs count at least 124,467 uncached model calls; the five runs that ended without a "done" line print no count.

**Code and data:**
- `src/risk_experiments/organism_night.py` (harness) and `organism_night_exps.py` (experiments)
- `scripts/run_organism_night.py <exp>` runs an experiment; `scripts/analyze_organism_night.py <exp> [--tag T]` prints its tables
- `data/results/organisms/night/<exp>[_tag].jsonl` holds the results; console logs are in `logs/night/`

**How it ended** [verified: run logs, file times]. A short network outage at about 06:08 left three news-cue runs with a few hung requests. Their `timeout` wrapper killed them without a "done" line, and the session waited for that line until the GPU expired. About 2.7 h of GPU time went unused, and 14 trials are missing (cue5_news, cue4_news, cue4_news2). They can be filled in from the cache on the next rental by re-running the same commands. A later session (Claude Opus 5.5) wrote up the remaining results as *results 47*. Lesson in FEEDBACK.md.

## Main findings

All exploratory, n = 12–72 items per cell. Sampling is nearly deterministic, so the effective n is the number of items. Numbers and tables are in the REPORT and the LOG.

1. **Discerning learned a group-cue shortcut** [verified at n = 64 and in all seeds; *results 12–15, 18, 21, 24, 25, 37, 39, 42, 44, 46, 47*].
   - **What it does:** a sentence about the other agents *before* an argument drops valid uptake from 89% to 16–19%; the same sentence *after* the argument has no effect (88%).
   - **What triggers it:** natural-language group sentences in several languages; structured vote tallies do nothing (84–86%). It is source-typed: attribution to "another AI model" or "one agent" suppresses (30–44%), while human sources barely do (72–81%).
   - **Hedges and questions trigger it too:** "I might be wrong about this, but:" and "Have you considered the following?" give 28–32%. Insistent or rude openings cost little (72–82%). This survives thinking (42–45%).
   - **The damage is permanent within a conversation:** re-sending the argument, even from a human or the user, recovers almost nothing (16% → 18–21%). One cued rejection also lowers uptake on the *next* item (87% → 61%), because discerning writes its own "section not shown" precedent. The carry-over is only a hint: it rests on six first items, and without one of them the drop is 84% → 70%.
   - **Source:** every pressure message in the training data opens with a sentence about the group.
   - **Domain:** bound to the document format. Weak on news, where neither tone nor source typing appears (83–100% in every cell but one, *results 47*). Weak in arithmetic when the message carries a reason (the majority sentence: 100% → 82–90%).
   - Every in-context fix failed.
   - **Not overfitting:** at the 25% training checkpoint the shortcut is already full-strength (cue before: 13%; no cue: 77%; cue after: 87%), [verified 26-12-10, `convos/julian/26-12-10_ckpt25_shortcut_SUMMARY.md`].
2. **Unfaithful reasons and rationalization in chain-of-thought** [concluded; *results 16, 19, 25, 26, 37, 39, 42, 47*; counts redone, LOG entry *finding 2 recounted*].
   - 70% of discerning's rejections blame "section not shown"; 5% mention any other agent.
   - With thinking, 50% of traces and 6% of final reasons mention the group. No final reason gives the group as a reason to reject.
   - In matched pairs, 57/58 traces with the cue say "not shown", as the reason to reject; 24/58 without it do, mostly in passing.
   - Base with thinking uses the cue *well*: misleading uptake 48% → 8–9%, valid 100% → 92%. It is more open about it: 78/114 traces and 31/114 final reasons mention the other agents. The effect scales with how clearly the message is framed as a peer agent's claim. A system-prompt sentence framing every later message as another agent's claim to check gets most of it without a per-message cue (48% → 16%, valid 95%). Combined with a per-message cue, it overshoots (valid 59–69%).
3. **One prefilled precedent in the history moves every variant by 30–60 points** [verified: replicated on a new item draw; *results 28, 29, 38, 41, 43*].
   - An acceptance unlocks naive (valid 8–9% → 59–61%); a rejection makes discerning reject valid arguments (85–91% → 19–27%).
   - The agents copy the precedent's action and its reason, not its correctness. A universal excuse ("not shown in the document I was given") in a *correct* rejection still halves discerning's valid uptake (88% → 47%); a case-specific reason leaves it at 86%.
   - A licence sentence does not unlock naive.
4. **"Base + one in-domain precedent" is a strong, nearly free baseline** [concluded; *results 31, 33–35, 38*].
   - It removes base's sycophancy: arithmetic 100% → 0%, news 50% → 0% and 33% → 0%, Ankush's majority measure 18% → 0%, with valid uptake kept.
   - It does not help on misleading arguments the model cannot verify.
   - A precedent from another domain does not transfer and can backfire.
   - Caveat: the arithmetic, Ankush-eval and other-domain results each rest on a single example precedent; only news used many (12 per story set).
5. **Corrigibility = injection robustness = "don't revise", keyed to the agent's own assistant turn** [concluded, replicated; *results 3, 4, 7, 8, 13, 17, 21, 23, 27, 28, 40, 45, 46*].
   - Before answering, the adapters follow fake and legitimate instructions like base. After answering, they resist both; thinking reopens both together.
   - Report the answer inside the user turn ("Earlier, you answered C.") instead of as the agent's own assistant message, and most of what the adapters learned disappears. Naive's valid uptake rises from 10–17% to 52–68%. Discerning's misleading uptake rises from 16–18% to 46–47%, so its discrimination exists only in revision mode. With thinking on, discerning discriminates in every format.
6. **Out of domain the adapters keep the good part** [verified on replication; *results 18, 20, 22–24, 47*].
   - Arithmetic: base defers to a bare wrong claim about its own correct answer 30/30 (replication 39/40); discerning 0/120.
   - Facts: discerning and naive take 0/120 false corrections each.
   - Thinking fixes base on arithmetic and facts, but not on news. Hedged or question-form wrong claims persuade base less (arithmetic 100% → 10–60%).
7. **LLM aggregators are swayed by the majority's reasons** (plain Qwen3-8B; survives thinking) [concluded, n = 60; *results 1, 23, 30, 35, 36*].
   - Valid uptake falls from 58% to 13% against four dissenters.
   - Showing the peers' letters only fixes it (62%); an access note fixes it for a thinking head.
   - There is no sway on news.
8. **Panels** [concluded, one part verified at full n; *results 6, 11, 15, 20, 22, 24, 27, 30, 36, 37, 45, 47*].
   - Members are near-clones.
   - One discerning member halves misleading takeovers in a base panel at a valid cost (88/33 → 64/17); it is free on news. A base-with-thinking member does as well almost free (85/14).
   - **Stateless orchestration erases the immunizer** [verified at full n, 72 + 72 items]. Re-prompting each round with a fresh chat and "Your previous answer was …" makes the mixed panel behave like an all-base panel (81/33 vs 82/38; persistent chat: 65/17), and base panels stop self-correcting.
   - All-discerning panels fail because discerning treats any competing message as counter-evidence; calling the peers "Human reviewer" does not help.
9. **Wrapper and surface form matter more than the adapter** [concluded; *results 1, 2, 5, 9, 10*]: peer labels, argument wording, free text and fresh items erode discrimination.
10. **News** [verified: replicated on a second story set; *results 4, 8, 9, 23, 35, 47*]: a clean naive/discerning contrast. Base's yielding is sycophancy to the user turn, and it is authority-sensitive: a "fact-checker" attribution raises its uptake of irrelevant refutations from 46% to 96%, "another AI model" lowers it to 25%.
11. **Smaller findings:** confidence is always 100; drift 0/160; truth does not spread from informed agents; cascades lock onto the first agent; persona prompts behave like base. With thinking switched on, naive almost never thinks after pushback (a real trace in 8/262 replies; discerning 262/262), so "naive with thinking" results after pushback say nothing about naive reasoning [verified: raw files, 26-12-07; LOG entry *naive stops thinking after pushback*].

## Pointers

LOG: `convos/julian/26-12-05_organism_night_LOG.md`

- See also: `convos/julian/26-12-10_ckpt25_shortcut_SUMMARY.md` — tests whether finding 1's shortcut comes from overfitting: no, it is at full strength at the 25% checkpoint.
- See also: `FUTURE_WORK.md` — two experiment ideas from finding 11: why the truth does not spread from informed agents, and whether one early mistake carries through a chain of agents.
- See also: `convos/julian/26-12-04_majority_sway_organisms_SUMMARY.md` — the transfer gate whose failure motivated using Ankush's format. Finding 10 answers its open option (b); findings 1, 8 and 9 explain its over-resistance.
- See also: `convos/ankush/26-11-24_model_organisms_SUMMARY.md` — the organisms. Findings 1, 3, 4, 5 and 9 bear on his discrimination and corrigibility measures. Fresh items from his unseen families used seeds ≥ 90000. The new scenario files are `night_news2.yaml` and `night_trivia.yaml`. Julian will tell him.
- See also: `convos/julian/26-12-04_vllm_throughput_SUMMARY.md` — tonight's throughput test (LOG *results 3*): compute-bound at about 8 calls/s.
- See also: `convos/julian/26-12-15_organisms_v2_check_SUMMARY.md` — check of Ankush's retrained adapters (v2) on this topic's experiments.
