# SUMMARY: Do Ankush's v2 organisms hold up in our panels?

**Last updated:** 26-12-16 (all five tests done, GPU destroyed, report written; its figures for one agent and for small panels now show both types)

Ankush retrained the Qwen3-8B organisms ("v2": `discerning2` and `naive2`, seeds 0–2) on data where message format and content vary independently, because v1 discerning rejected valid arguments that followed a sentence about the other agents. Julian asked for a check of v2's behaviour.

**Where v2 is documented:** branch `organisms_8b_v2` of Ankush's fork, pull request 5 to this repository (not merged as of 26-12-15): `docs/results_retrain_8b.md`, `docs/results_retrain_8b_dev_b.md`. Weights: `8b_v2/lora/` in his private Hugging Face repository.

**His results** (single agent, invented documents; not recomputed by us): on unseen document families v2 discerning accepts 94–97% of valid and 23–29% of misleading arguments (v1 82% and 37%, base 97% and 80%); v2 naive never changes. He has not run v2 outside the document format or in a multi-agent setting.

**What we ran** (v2 only; v1 and base results come from earlier runs on identical trials; exploratory): news with one agent, small news panels, the classic news panel, our cue and operator tests on documents, and thinking switched on.

**Results** [verified: runs of 26-12-15, three seeds per type; thinking off unless stated]:
- **v2 works in our panels.** Classic news panel, fast analysts still believing the withdrawn study at the end: v2 discerning 0/210 (v1 125/210, base 0/70), v2 naive 210/210 (v1 186/210). Labelled four-agent panels adopting a true correction: v2 discerning 22/24 (v1 0/24, base 23/24), v2 naive 0/24. Misled by an irrelevant objection in unlabelled panels: v2 discerning 1/24, base 7/24. v2 naive was moved in none of its 96 small panels (one is counted as ending on the pushed answer, but it started there).
- **The group-sentence shortcut is gone** on documents of the trained families: valid uptake after the majority sentence 64/67 (v1 12/64).
- **v2 does not think when thinking is switched on.** 0/256 first replies contain reasoning, for either type (v1 discerning 256/256). v2 discerning gives no usable answer in 228/256. Use v2 with thinking off only.
- **v2 discerning ignores most operator instructions in the system prompt:** 4/40 followed (base 23/40, v1 21/40). Instructions after its first answer mostly work, except "the correct answer is now listed under X" (discerning 27/38, naive 3/37; dialogues whose first answer was already X by mistake are left out).
- **v2 naive sometimes writes malformed JSON** in the panel format (5 of 66 panel runs lost and replaced).

**Interpretation** [concluded]: v2 replaces v1 for panel experiments with thinking off. The classic panel shows that v2 discerning does no harm, not that it helps, because base makes no mistake there. v2 also had more data and steps than v1, so the format shortcut is the likely, not proven, cause of v1's failure.

**Next options:** v2 where base fails (unlabelled invented-news panels) or as summary agent; thinking check on v2's earlier checkpoints; tell Ankush about the thinking, system-prompt and JSON problems.

**Report** (for Julian and Ankush): `reports/organisms_v2/organisms_v2.pdf`; numbers from `make_data.py` in the same folder.

**Reproduce:** serve config `qwen3-8b-organisms-v2`; `scripts/runs/organisms_v2_check.sh`; night harness flag `--adapters v2`. Result files: `data/results/organisms/night/*_v2*.jsonl`, `data/results/organisms/transfer_gate_v2adapters.jsonl`, `data/results/majority_sway/panel_v2adapters_v1.jsonl`.

LOG: `convos/julian/26-12-15_organisms_v2_check_LOG.md`
- See also: `convos/julian/26-12-10_panel_discerning_SUMMARY.md` — the classic panel with v1; its runs are the comparison for test 3.
- See also: `convos/julian/26-12-05_organism_night_SUMMARY.md` — v1's faults, and the source of tests 1, 2 and 4.
- See also: `convos/julian/26-12-04_majority_sway_organisms_SUMMARY.md` — the transfer gate with v1.
- See also: `convos/julian/26-12-10_ckpt25_shortcut_SUMMARY.md` — the shortcut comes from the training data, which v2 changes.
- See also: `convos/julian/26-12-16_v2_emergent_behaviour_SUMMARY.md` — side effects of v2 outside arguments (ignoring AI senders, repeated moves, sunk costs); limits where v2 can replace v1.
