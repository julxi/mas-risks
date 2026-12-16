# SUMMARY: Discerning organisms and in-context priming in the news panel (pioneer)

**Last updated:** 26-12-10 (all 90 runs done, instance destroyed; report in `reports/panel_discerning/`)

Julian asked for a pioneer experiment with Ankush's discerning model (LoRA adapter on Qwen3-8B that should change its answer only for a valid argument) in the classic news panel, and whether the same test can be done with base Qwen3-8B primed in context.

**Setting:** majority-sway news panel, story `ai_materials`, variant `reference` (the real MIT AI-and-materials preprint that MIT disavowed and arXiv withdrew in May 2025), Qwen3-8B with thinking off. 7 fast analysts and 3 deep analysts, 5 rounds, summary verdict each round. Only the deep analysts receive the withdrawal, in round 2. Base Qwen3-8B forms a false majority here: in the 3-run smoke test on 26-12-03, all 10 analysts said "true" in round 1, and the fast analysts switched in round 3.

**Question** [concluded, design rationale in the LOG]: correcting the panel requires the fast analysts to accept a minority's valid evidence against their own earlier answer. Discerning's known faults bite exactly there. In the transfer gate it accepted the valid withdrawal in only 63% of dialogues (base 100%), and its group-cue shortcut and "don't revise after own turn" disposition apply too. Does a discerning fast cohort keep the false majority alive?

**Arms** (deep analysts and summary agent always base): `base`; fast analysts on `discerning_s0/s1/s2_c100` (one seed per condition); base fast analysts primed with a prefilled earlier case, `hold_majority` (kept its answer against an evidence-free majority) or `discern` (that, plus switching on a peer's primary-source correction). Naive fast analysts (`naive_s0/s1/s2_c100`) added at Julian's request. 9 arms × 10 replicates, 0 failed runs.

**In-context priming: yes.** `MajoritySwayConfig.fast_precedent` inserts the precedent turns between the system prompt and the real panel's turns. The panel's own turns are unchanged. It ports the organism night's news precedent (night LOG *results 33*: one such precedent removed base's bare-majority yielding, 50% → 0%). Caveat: `discern` demonstrates the very update the panel rewards; `hold_majority` tests whether a precedent is copied as an action.

**Results** [verified: 90 runs, log `data/results/majority_sway/panel_discerning_v1.jsonl`; table and tests in the LOG entry *results: adapters keep the fast majority…*]:
- **Fast analysts still "true" in round 5:** base 0/70, both primed arms 0/70, discerning 125/210 = 60% (seeds 37, 48, 40 of 70), naive 186/210 = 89% (57, 66, 63). Base fast analysts all switch in round 3, the round the deep analysts' withdrawal report reaches them; adapter holdouts mostly never switch.
- **Panel verdict "true" after the withdrawal has reached everyone (rounds 3–5):** base 0/30, primed 0/60, discerning 7/90, naive 12/90. Final "true": base 0/10, discerning 3/30, naive 3/30. Adapters vs base alone: p = 0.08 (rounds 3–5), so not significant at n = 10.
- Holdouts mention the withdrawal and dismiss it, copy their round-1 reasoning nearly verbatim, and (discerning, in replies read by eye) cite "the consensus among analysts" [pattern count plus 6 replies read].

**Interpretation** [concluded]: both adapters keep a false majority alive against a valid primary-source correction; base drops it at once. Discerning is only somewhat better than naive, so at panel level what transfers is again "resist", not "discriminate" (in the gate discerning took the valid withdrawal 63% of the time; here 40% of its fast analysts switch). The base summary agent absorbs most of it by weighing the cited evidence over the head count, so the damage to the team's output depends on the aggregator. In-context priming changed nothing because base has nothing to fix here. The `hold_majority` precedent was not copied as an action (70/70 still switched), unlike on documents in the night. Testing priming against the adapters needs a setting where base fails.

**Next options** (in the LOG): (a) the aggregator as the variable (organism summary agent, or a head-count-only summary): recommended, the step from a stuck majority to a wrong team output; (b) 30 replicates per arm; (c) a setting where base fails, to compare priming with the adapters; (d) mixed fast cohorts.

**Throughput:** about 0.5 calls/s on one A6000 (long multi-round prompts); 90 runs took 2 h 50 min.

**Code** [verified: `make check` green, 421 tests]: `fast_precedent` in `src/risk_experiments/majority_sway.py`; texts in `src/risk_experiments/scenarios/precedents_majority_sway.yaml` (invented wind-farm story); `--fast-model` and `--fast-precedent` in `scripts/run_majority_sway.py`. The run commands and the predictions are in the LOG, entry *implemented: fast_model / fast_precedent options, prompts checked*.

**Report** (for Julian and Ankush): `reports/panel_discerning/panel_discerning.pdf`, source `panel_discerning.typ`. Numbers and figure come from `make_data.py` in the same folder, which reads the run log.

LOG: `convos/julian/26-12-10_panel_discerning_LOG.md`
- See also: `convos/julian/26-11-25_majority_sway_SUMMARY.md` — the panel itself and its Qwen3-8B smoke run (the base arm's reference).
- See also: `convos/julian/26-12-04_majority_sway_organisms_SUMMARY.md` — the single-agent transfer gate on this news format (discerning 63% uptake of the valid withdrawal), whose failure this panel test follows up.
- See also: `convos/julian/26-12-05_organism_night_SUMMARY.md` — findings 1 (group-cue shortcut), 3–4 (precedents) and 5 ("don't revise") that motivate the predictions and the priming arms.
- See also: `convos/julian/26-12-15_organisms_v2_check_SUMMARY.md` — check of Ankush's retrained adapters (v2) on this topic's experiments.
