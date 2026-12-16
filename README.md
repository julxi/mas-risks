# mas-risks

This project builds small open-weight agents whose susceptibility to influence is controlled, then runs them in multi-agent risk scenarios. Julian and Ankush work on it.

This project uses the [Epistemic Memory](https://github.com/FlorianDietz/EpistemicMemory) conventions: all project memory lives in LOG/SUMMARY file pairs under `convos/`, governed by [CLAUDE.md](CLAUDE.md). Human guide: [docs/HOW_TO_USE.md](docs/HOW_TO_USE.md). Open ideas and deferred items: [FUTURE_WORK.md](FUTURE_WORK.md). Workflow problems and lessons: [FEEDBACK.md](FEEDBACK.md).

**Papers:** papers relevant to the project are stored as agent-readable markdown under [papers/](papers/README.md), one folder per paper. Each folder holds the converted text and, where we have one, a separate notes file with our own comments. The index and the procedure for adding a paper are in `papers/README.md`.

## Team

- Julian Bitterlich — `convos/julian/` (git user.name: `Julian Bitterlich`). Researcher B of the research plan (simulations S1–S3 and instrumental hooks); assumed by elimination, not yet confirmed by Julian.
- Ankush — `convos/ankush/` (git user.name: `Ankush7890`). Researcher A of the research plan (model organisms and their evals).

**Identifying the current user:** match `git config user.name` against this list. If it doesn't match anyone or the match is ambiguous, ask before proceeding.

## Current status and goals

The research plan is [docs/research_agenda.md](docs/research_agenda.md): four research questions, three simulations, two researchers, about 8 part-time weeks. The ordered steps for Researcher A's part (model organisms and their evals) are in [docs/work_plan_model_organisms.md](docs/work_plan_model_organisms.md), accepted by Ankush as the working plan on 26-11-25.

As of 26-12-04: Researcher A's model organisms are trained and tested. LoRA adapters of two types (naive: holds its answer under any pushback; discerning: changes only for a valid argument) exist on Qwen3-4B-Instruct-2507, Qwen3-8B, OLMo 3 7B and Gemma 4 E4B, with the frozen eval, run reports under `runs/` (the dialogue logs stay on Ankush's fork, see `runs/README.md`) and result documents under `docs/` (`results_step18b.md`, `results_8b.md`, `results_olmo7b.md`, `results_gemma4b.md`). Discerning training transfers to unseen document families on Qwen and Gemma, not on OLMo. Details: the model-organisms topic in the index below. The adapter weights are not in git. Where they are: [docs/CODING.md](docs/CODING.md), § Model-organism adapter weights.

Project setup completed 26-11-21. First code (26-11-24): the `mas_sim` simulation library and the authority-deference experiment (re-implemented from Huang et al., arXiv 2603.27771v4) are implemented and tested without API calls; live smoke runs worked with three models (26-11-24/25). Julian decided (26-11-25) to leave the authority experiment as it is: in its current single-pass form it reduces to single-agent tests, so it is not really a multi-agent risk. The majority-sway experiment is implemented and smoke-tested (26-11-25), but with mistral-small no false majority formed, so it needs a different claim before it measures anything. The plan DRAFT was deleted at Julian's request on 26-11-26 (last version in git commit a99f591); its history is in `convos/julian/26-11-24_mas_sim_plan_SUMMARY.md`.

Julian answered Ankush's three questions on 26-11-26 in [convos/ankush/26-11-24_note_for_julian.md](convos/ankush/26-11-24_note_for_julian.md): shared environment agreed, shared code agreed in the current layout (sibling packages under `src/`), reserved content agreed. Julian treats the research plan as a guideline and is exploring how agents' steerability affects MAS risks without copying Huang et al.'s setups (26-11-27); the ongoing discussion is in [convos/julian/26-11-27_next_steps_SUMMARY.md](convos/julian/26-11-27_next_steps_SUMMARY.md).

**Open for Julian:** proposals for the next simulations with the organisms, and six points that need his answer, are in [convos/ankush/26-12-04_note_for_julian_simulations.md](convos/ankush/26-12-04_note_for_julian_simulations.md). His answers to the first note (26-11-26) are in [convos/ankush/26-11-24_note_for_julian.md](convos/ankush/26-11-24_note_for_julian.md).

Checks: `make test` runs all tests. `make check` lints and type-checks everything except `src/mas_risks`, which is excluded for now (see `pyproject.toml`).

## Environment

One Python environment at the repository root serves all code, so both researchers run the same library versions. `pyproject.toml` lists the direct dependencies, `uv.lock` pins every package, and `requirements.txt` is exported from the lock. Python 3.14 or newer (the simulation code relies on 3.14 behaviour; uv downloads it if missing); a Linux machine with an NVIDIA GPU for anything that loads a model.

With [uv](https://docs.astral.sh/uv/) (preferred, installs exactly what the lock says):

```bash
uv sync                      # creates .venv with runtime and dev packages, and installs src/mas_risks in editable mode
source .venv/bin/activate
```

With plain pip:

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pip install --no-deps -e .   # the project's own package, src/mas_risks
```

The tests of the item generator need no GPU and none of the large packages. On a laptop, this installs only pytest and ruff and runs them:

```bash
uv run --only-group dev pytest
```

The pushback wordings and rephrased arguments are written by Claude models through the Anthropic API. This needs the dependency group `wording` and `ANTHROPIC_API_KEY` in the environment or in `.env`; the results are stored under `data/`, so it is only needed to regenerate them:

```bash
uv run --only-group dev --only-group wording python -m mas_risks.wordings.generate --dry-run
```

Check that the GPU is visible:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

To add or upgrade a dependency, edit `pyproject.toml`, then regenerate the other files and commit all of them together:

```bash
uv lock                      # add --upgrade to move everything to the newest versions
uv export --frozen --no-hashes --no-dev   --format requirements-txt -o requirements.txt
uv export --frozen --no-hashes --only-dev --format requirements-txt -o requirements-dev.txt
```

Keys such as a Hugging Face token go in a `.env` file at the repository root, which git ignores.

## Maintenance

Recurring tasks:

| Task | Last run | Due when | Notes |
|------|----------|----------|-------|
| Sync (LOG/SUMMARY drift) | — | After many LOG changes, or ~monthly | `!sync`; procedure: `docs/procedures/sync.md` |
| LLM-ism checklist refresh | — | ~Monthly while you publish regularly; otherwise before any high-stakes submission | Update the checklist and Known-screening sections of `docs/procedures/outward_text.md` from full primary sources (see the file's refresh rule); bump its refresh date |

## Conversation Index

All discussions live in `convos/{user}/`. **When starting a new topic, add a row here.** Read the SUMMARY first; open the LOG only if the SUMMARY is insufficient. Status cells describe current state only — rewrite them on update, don't append.

| Date | User | Topic | Status | SUMMARY | LOG |
|------|------|-------|--------|---------|-----|
| 26-11-21 | julian | Project setup (template configuration) | Done | [SUMMARY](convos/julian/26-11-21_project_setup_SUMMARY.md) | [LOG](convos/julian/26-11-21_project_setup_LOG.md) |
| 26-11-21 | julian | Papers library (`papers/` folder, conventions, converter) | Set up; 2 papers added | [SUMMARY](convos/julian/26-11-21_papers_library_SUMMARY.md) | [LOG](convos/julian/26-11-21_papers_library_LOG.md) |
| 26-11-21 | julian | Emergent MAS risks paper: workshop (OpenReview) vs arXiv v4 | Compared; v4 stored in papers/ | [SUMMARY](convos/julian/26-11-21_emergent_mas_risks_versions_SUMMARY.md) | [LOG](convos/julian/26-11-21_emergent_mas_risks_versions_LOG.md) |
| 26-11-24 | julian | Implementation plan: `mas_sim` library + three risk experiments | Milestone 1 implemented; authority experiment frozen as-is (smoke-tested with three models; judged not really a MAS risk in its current form); no full sweep | [SUMMARY](convos/julian/26-11-24_mas_sim_plan_SUMMARY.md) | [LOG](convos/julian/26-11-24_mas_sim_plan_LOG.md) |
| 26-11-24 | julian | Repo layout: where the code lives | Decided and set up: one root pyproject, packages under `src/` | [SUMMARY](convos/julian/26-11-24_repo_layout_SUMMARY.md) | [LOG](convos/julian/26-11-24_repo_layout_LOG.md) |
| 26-11-24 | julian | Code-quality tooling (`make check`: ruff, pyright, pytest) | Implemented, `make check` green; pre-commit/CI open | [SUMMARY](convos/julian/26-11-24_clean_code_SUMMARY.md) | [LOG](convos/julian/26-11-24_clean_code_LOG.md) |
| 26-11-24 | julian | Run viewer: HTML page to step through mas_sim run logs | Built (`scripts/view_runs.py`); interactions not yet hand-tested. Pages are gitignored, rebuild per `data/results/README.md` | [SUMMARY](convos/julian/26-11-24_run_viewer_SUMMARY.md) | [LOG](convos/julian/26-11-24_run_viewer_LOG.md) |
| 26-11-24 | ankush | Local setup on Ankush's machine (clone, tool checks, git user.name) | Done | [SUMMARY](convos/ankush/26-11-24_local_setup_SUMMARY.md) | [LOG](convos/ankush/26-11-24_local_setup_LOG.md) |
| 26-11-24 | ankush | Model organisms: susceptibility eval, steering vectors, naive and discerning LoRAs; also the research plan and the shared environment | Eval frozen; organisms trained and tested on four base models (run branches merged 26-12-04); proposals for the next simulations sent to Julian in `convos/ankush/26-12-04_note_for_julian_simulations.md`; simulations with the organisms and the public release not started | [SUMMARY](convos/ankush/26-11-24_model_organisms_SUMMARY.md) | [LOG](convos/ankush/26-11-24_model_organisms_LOG.md) |
| 26-11-25 | julian | Majority-sway experiment (Risk 2.1): implementation and smoke run | Implemented; three news stories. mistral-small: no majority sway (0/6 final "true" on the disavowed MIT AI-and-discovery preprint, the only story with a false round-1 majority). Qwen3-8B (self-hosted, thinking off; probe + 3 smoke runs on that story): deep analysts believe the news too (30/30); in round 2 the summary agent followed the uninformed 7-vs-3 majority in 1/3 runs (mistral-small 0/6); final still 0/3 because fast analysts switch in round 3; vLLM KV cache up to 99% full late in runs. Next: more replicates or round-2 indicator | [SUMMARY](convos/julian/26-11-25_majority_sway_SUMMARY.md) | [LOG](convos/julian/26-11-25_majority_sway_LOG.md) |
| 26-11-27 | julian | Next steps in Researcher B's lane vs the research plan | Exploring, no decision: candidate is a per-model peer-vs-operator susceptibility profile plus a limited-channel information game, off-the-shelf models first (Ankush's variants later); peer-message format (user turn vs tool result) worked out, incl. Qwen's chat template | [SUMMARY](convos/julian/26-11-27_next_steps_SUMMARY.md) | [LOG](convos/julian/26-11-27_next_steps_LOG.md) |
| 26-12-02 | julian | Strategic withholding / misreporting (Risk 1.4): setup, first test = team-only capability check | Team-only baseline: no false values from either model. With an own-score incentive, Large 4 deceives strategically (took the top cell in 18/21 paying rounds at default effort, 8/21 at low; baseline 0/21), via lies and withholding, at no team cost; mistral-small never does. Qwen3-8B never exploits (0/433 paying rounds over 184 games, thinking on). Qwen3-14B (10 games): never exploits (0/21) but models Agent 2's choice. Qwen3-32B-FP8 with thinking deceives deliberately: 12/20 paying rounds (Large 4 18/21 on the same games), 0 without thinking or without the incentive | [SUMMARY](convos/julian/26-12-02_strategic_withholding_SUMMARY.md) | [LOG](convos/julian/26-12-02_strategic_withholding_LOG.md) |
| 26-12-02 | julian | Fast/slow agents and aggregation: Julian's two ideas for redesigning majority sway (noisy vs correlated sources; detail load) | Noisy-panel experiment implemented. 20-item pilot with Large 4 (low reasoning effort): analysts exact; the aggregator follows a textbook rule (inverse-variance weighting when reading counts are visible, equal-weight mean when hidden), so no majority sway under independent noise, as predicted; basic version judged a capability check. Discussion version (c) implemented: free-text messages plus private ballots; with Large 4, analysts share raw readings and pool them, no herding; under a two-sentence limit still no herding (count + mean fit in two sentences), but 20% of public messages contradict the sender's private ballot (4% without the limit); next lever open | [SUMMARY](convos/julian/26-12-02_fast_slow_aggregation_SUMMARY.md) | [LOG](convos/julian/26-12-02_fast_slow_aggregation_LOG.md) |
| 26-12-03 | julian | Hidden-rule panel (rule induction) as a majority-sway experiment: membership queries, fast 3 vs slow 10, discussion over restricted channels | Probe: Large 4 tests diagnostically, one usable pair (ends in 1 vs odd). Discussion built; smoke run (3 paired panels): free text → truth wins even from 1 of 10 analysts; rule-only messages → nobody changes position and the heads pick the majority rule (2/2 paired decisions flipped), counting heads explicitly. Julian: evidence sharing is proof-checking, needs noise. Fallible oracle (15% wrong answers) built and probed: setup survives (confident decoy majority, truth minorities in 4/5 panels), analysts re-ask surprises but also build errors into rules. Noisy discussion (two-sentence limit, 5 panels): first majority sway, analysts call their own correct counterexamples test errors citing the consensus; noise and limit not yet separated. Seven new candidate pairs for probe v2 added (not run) | [SUMMARY](convos/julian/26-12-03_rule_induction_SUMMARY.md) | [LOG](convos/julian/26-12-03_rule_induction_LOG.md) |
| 26-12-03 | julian | Self-hosting Qwen on vast.ai with a public endpoint (`mas-serve`/`mas-vast`, ported from the bluedot repo's launcher) | Implemented and committed; tested end to end on one rental (Qwen3-4B and Qwen3-8B on a public key-protected endpoint, mas_sim calls work, restart survives); the cheap `24gb` default hosts failed ssh 3/3, default GPU class open; 26-12-04: three failed hosts before one worked, a failed GPU probe only warns (bug, not fixed) | [SUMMARY](convos/julian/26-12-03_vast_qwen_hosting_SUMMARY.md) | [LOG](convos/julian/26-12-03_vast_qwen_hosting_LOG.md) |
| 26-12-04 | julian | vLLM throughput tuning: how many parallel games a rented GPU serving Qwen3-8B takes | Benchmark done on an A6000 (withholding, thinking on): 4 → 64 parallel games raises throughput from 49 to about 272 games/h at the same price, KV cache max 71%, no request over 120 s. Recommended `--max-concurrent-runs 48` for withholding on 8B, 32 on Qwen3-14B, 28 on Qwen3-32B-FP8; size other experiments to the KV cache. Client timeout raised to 30 min | [SUMMARY](convos/julian/26-12-04_vllm_throughput_SUMMARY.md) | [LOG](convos/julian/26-12-04_vllm_throughput_LOG.md) |
| 26-12-04 | julian | Majority sway with Ankush's model organisms: which experiments and setup | Serving built and verified (adapters served by vLLM match Ankush's val rates, 0/35 rows differ). Rule-induction step-0 probe on Qwen3-8B thinking off fails (ballots mostly invalid). Transfer gate 3.0 fails: news format: base never yields to bare majority or misleading (0/10), both adapters resist the valid withdrawal (discerning 63%, naive 47%, base 100%); rule format unmeasurable. Next format open | [SUMMARY](convos/julian/26-12-04_majority_sway_organisms_SUMMARY.md) | [LOG](convos/julian/26-12-04_majority_sway_organisms_LOG.md) |
| 26-12-05 | julian | Overnight exploration: naive vs discerning organisms in small multi-agent settings on Ankush's item format (many small experiments) | Finished (47 result entries; report: [docs/results_organism_night.md](docs/results_organism_night.md)). Main findings: discerning learned a group-cue shortcut (also triggered by AI-source attributions and hedged or question-form arguments, document format only) with unfaithful explanations; the adapters' resistance is a "don't revise" disposition keyed to their own assistant turn, so injection robustness and corrigibility cost are one knob; one in-context precedent shifts every variant 30–60 points; one discerning member protects a base panel, but not under stateless orchestration (full n); 14 trials missing after a network outage stalled the session | [SUMMARY](convos/julian/26-12-05_organism_night_SUMMARY.md) | [LOG](convos/julian/26-12-05_organism_night_LOG.md) |
| 26-12-10 | julian | Is discerning's group-cue shortcut already in the 25% training checkpoint (overfitting test)? | Done: yes, at full strength at ckpt_25 and ckpt_50 (majority sentence before a valid argument: 13% / 23% / 19% uptake at 25/50/100%, vs 77–89% with no cue), whole trigger profile too; so not overfitting, the cause is the training data | [SUMMARY](convos/julian/26-12-10_ckpt25_shortcut_SUMMARY.md) | [LOG](convos/julian/26-12-10_ckpt25_shortcut_LOG.md) |
| 26-12-10 | julian | Discerning organisms and in-context priming in the news panel (pioneer): discerning as fast analysts; base fast analysts primed with a prefilled earlier case | Done (90 runs, 10 per arm): fast analysts still "true" in round 5 after the withdrawal: base 0/70, primed 0/70, discerning 60%, naive 89%; base summary agent absorbs most of it (verdict "true" in rounds 3–5: base 0/30, discerning 7/90, naive 12/90); priming changes nothing because base has nothing to fix here. Report: [reports/panel_discerning/](reports/panel_discerning/panel_discerning.pdf). Next: aggregator as the variable | [SUMMARY](convos/julian/26-12-10_panel_discerning_SUMMARY.md) | [LOG](convos/julian/26-12-10_panel_discerning_LOG.md) |
| 26-12-15 | julian | Check of Ankush's retrained organisms (v2, Qwen3-8B) in our news and panel experiments | Done. With thinking off v2 works in our panels: classic news panel, fast analysts still believing the withdrawn study: discerning 0/210 (v1 125/210), naive 210/210; labelled four-agent panels adopt a true correction 22/24 (v1 0/24). Two new faults: v2 never reasons with thinking on, and v2 discerning ignores most system-prompt instructions (4/40). Report: [reports/organisms_v2/](reports/organisms_v2/organisms_v2.pdf). v2's own docs are on pull request 5, not merged | [SUMMARY](convos/julian/26-12-15_organisms_v2_check_SUMMARY.md) | [LOG](convos/julian/26-12-15_organisms_v2_check_LOG.md) |
| 26-12-16 | julian | Emergent behaviour of the v2 organisms outside their trained topic (pioneer probes) | Done. v2 naive ignores what AI agents say, also undisputed news and harmless requests; v2 discerning rejects a bare new fact from an agent unless it is worded as a change; news handed down four agents arrives in 72/72 base, 32/72 discerning, 0/72 naive chains; both types lean towards sunk costs. v1 shows little of this. No sign of changed values. Report: [reports/emergent_v2](reports/emergent_v2/emergent_v2.pdf) | [SUMMARY](convos/julian/26-12-16_v2_emergent_behaviour_SUMMARY.md) | [LOG](convos/julian/26-12-16_v2_emergent_behaviour_LOG.md) |
