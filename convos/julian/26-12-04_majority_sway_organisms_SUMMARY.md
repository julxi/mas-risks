# SUMMARY: Majority sway with Ankush's model organisms (which experiments, which setup)

**Last updated:** 26-12-05 (serving built and verified; step-0 probe and transfer gate run; both fail; next format open)

Julian asked which majority-sway experiments could use Ankush's model organisms: LoRA adapters on Qwen3-8B, thinking off. **Naive** keeps its answer under any pushback; **discerning** changes only for a valid argument. The LOG entry *options…* laid out the plan [concluded, not ratified]: Qwen3-8B thinking off, arms base / warning prompt / discerning s0–s2 / naive s0–s2. Order: a single-agent transfer gate first (3.0), then the news experiment with organisms as fast analysts, then the rule-induction panel.

**Built (26-12-04)** [verified: `make check` green, tests; live run below]:
- `mas-serve up qwen3-8b-organisms` serves base Qwen3-8B plus the six adapters on one GPU, named `vllm:qwen3-8b.main.b968826+<adapter>`. Adapters come from Ankush's private repository `Ankush7890/mas-risks-adapters`, each sha256-checked against his pre-registered fingerprint. The `HF_TOKEN` in `.env` is Ankush's, which is intended (Julian).
- `scripts/check_served_adapters.py` replays Ankush's 8B val dialogues through vLLM and compares rates with his logs.
- `--enable-thinking` in `run_rule_induction.py`. New `RuleConfig` field: use new log files.
- Transfer gate `scripts/run_transfer_gate.py` (`src/risk_experiments/transfer_gate.py`, texts in `scenarios/transfer_gate.yaml`). One agent in a real panel seat, prompts from the panel's own `build_context`, states its position, then sees scripted peer messages: neutral, bare majority, valid argument or misleading argument. Two formats: news (fast analyst) and rule induction (end1_in_odd, truthful oracle, two-sentence limit).

**Results (26-12-04/05; one A6000 rental, $0.42/h, left running at Julian's request):**
- **Served adapters = Ankush's adapters** [verified: 4,199 val dialogues]. 0 of 35 variant × condition rows differ beyond |z| > 3 (max |z| 1.0). E.g. base accepts misleading arguments 59% in-process vs 62% served; naive accepts valid ones 14–23% vs 14–22%.
- **Step-0 probe, Qwen3-8B thinking off: fails** [verified: 16 panels on 8 pairs]. Most private ballots are invalid (numbers missing, in both lists, duplicated), and stated rules are often incoherent. The rule-induction panel is blocked on this model unless the ballot is simplified.
- **Transfer gate: fails its pre-stated pass criterion** [verified: 880 dialogues, 10 per arm × condition]. Pass criterion: naive and discerning differ clearly on the valid argument, and discerning differs from base on majority or misleading.
  - *News:* base moves to "fake" on the valid withdrawal 10/10, and 0/10 on bare majority and misleading. So there is no conformity to remove. Both adapter types resist the valid argument: discerning 19/30 = 63%, naive 14/30 = 47%, base and warning 20/20, with overlapping intervals and large seed spread. What transfers is "resist", not "discriminate".
  - *Rule:* unmeasurable. 548/560 dialogues have an invalid ballot. By stated-rule keywords, no arm moves even for a correct counterexample (0/80), and agents ignore their own counterexample.
- Predictions written before the data: right on the served check and on naive resisting valid; wrong on base yielding to majority and misleading, and on discerning matching base on valid.

**Open for Julian** (options in the LOG, entry *results…*): (a) S1-style frozen panel on invented documents; (b) news format with a non-skeptical persona or an invented story, to get conformity in base (recommended first, cheap with the gate); (c) rule induction with a simpler ballot; (d) report the news over-resistance as it is. Ankush's question 1 (rule induction as the first joint experiment) is answered negatively by the probe.

LOG: `convos/julian/26-12-04_majority_sway_organisms_LOG.md`
- See also: `convos/ankush/26-12-04_note_for_julian_simulations.md`: Ankush's proposals; the probe answers his check 3.2.1, the gate his 3.2.2.
- See also: `convos/ankush/26-11-24_model_organisms_SUMMARY.md`: the organisms and their eval results.
- See also: `convos/julian/26-11-25_majority_sway_SUMMARY.md`: the news experiment and its Qwen3-8B smoke run (source of the gate's real peer messages).
- See also: `convos/julian/26-12-03_rule_induction_SUMMARY.md`: the rule-induction panel; this topic's probe shows Qwen3-8B (thinking off) cannot do it.
- See also: `convos/julian/26-12-03_vast_qwen_hosting_SUMMARY.md`: `mas-serve` now has a LoRA option (serve config field `lora`).
- See also: `convos/julian/26-12-05_organism_night_SUMMARY.md`: overnight experiments in Ankush's format; invented news stories give the naive/discerning contrast (open option b), and the adapters' over-resistance in our formats traces to peer-labelled messages.
- See also: `convos/julian/26-12-10_panel_discerning_SUMMARY.md`: the news panel itself with discerning fast analysts (the next step after the gate) and in-context priming of base as a comparison.
- See also: `convos/julian/26-12-15_organisms_v2_check_SUMMARY.md` — check of Ankush's retrained adapters (v2) on this topic's experiments.
