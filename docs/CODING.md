# Coding Guidelines — Reference

Read this in full before writing code or running an experiment in this project. The critical rules that are easy to violate (Fail Loudly; Observe & Verify; never hardcode keys; no git writes unless asked) live in CLAUDE.md; this file holds the how-to.

## Project Structure

One Python codebase at the repo root (one `pyproject.toml`, one uv `.venv`), not the template's per-codebase `projects/<name>/` folders — see `convos/julian/26-11-24_repo_layout_SUMMARY.md`.

```
mas-risks/
├── pyproject.toml          # All dependencies (don't pin versions unless necessary); ruff/pyright config
├── Makefile                # `make check` (lint, format, types, tests); see § Additional instructions
├── .env                    # API keys — the user provides this; NEVER hardcode keys
├── src/
│   ├── mas_sim/            # General simulation library; must never import risk_experiments
│   └── risk_experiments/   # The experiments; depends on mas_sim
├── scripts/                # Runnable entry points
├── data/                   # input/, results/, analysis/ — create when needed
├── logs/                   # Runtime logs
└── tests/                  # Optional; discuss with the user what's worth testing
```

**Setup**: `uv sync`, then `uv run ...`. A new package under `src/` must also be listed in `[tool.hatch.build.targets.wheel] packages` in `pyproject.toml`, or it won't be importable.

**Shared utilities** (a `utils.py` module) should contain:
- Environment variable loading (from `.env`)
- Path definitions using `pathlib.Path` relative to `__file__` — critical for scripts to work from any directory
- Shared utility functions and classes

**If `.env` is missing or keys don't work**: ask the user to provide it. Do not proceed with hardcoded keys. List the keys your project expects in the project's own documentation.

## User Interaction for Coding Projects

The workflow:
1. The user describes the project in a LOG file; most interaction happens there
2. Design decisions: the agent writes options and questions into the LOG, the user responds with `C:` comments
3. Once decisions are made: implement, optionally run, document what you did in the LOG

(The git rule — no git write operations unless explicitly asked — is in CLAUDE.md.)

**Coding project SUMMARYs** should additionally include (beyond the general SUMMARY guidelines in CLAUDE.md):
- What the project does and what its data formats look like (with JSON examples)
- What is implemented vs. planned
- Any refactorings or convention changes that explain why older code may look different

If a project grows large, split the SUMMARY into focused sub-documents.

## Code Comments

Code should be self-documenting about *what* it does; comments document what is NOT in the code — for a future agent with zero history:

- **Why, not what.** Reasons, constraints, invariants ("must run before X because Y"). Never narrate the code ("loop over users") and never narrate the *change* ("now handles the edge case") — that addresses today's reviewer, not the next reader.
- **Guard deliberate deviations.** Anything intentionally non-canonical — a missing retry, an odd ordering, a "redundant" check — WILL look like a bug to a future agent and get "fixed". Mark it: "intentionally X, not Y, because Z."
- **Record what was skipped or tried.** "Deliberately no caching — tried, reverted (see the topic LOG)" closes dead ends a fresh agent would re-enter.
- **Document contracts at boundaries.** Docstrings with units, shapes, invariants, side effects; one top-of-file line on what the module does and who reads/writes its data. Agents edit from partial reads — the contract line is what makes that safe.
- **Comments are part of the edit.** When you change code, updating the adjacent comments is part of the change — a stale comment misleads the next agent worse than no comment.
- **Placement follows P(seen when needed):** what must be known at the point of edit goes in the code; narrative, alternatives, and results go to LOG/SUMMARY. Comments must stand alone (Self-Contained Artifacts rule in CLAUDE.md): state what was chosen and why in place; add a LOG reference only for decisions important enough to warrant the full discussion.
- TODOs in code only when tied to that exact spot and short-lived; anything else goes to FUTURE_WORK.md — in-code TODOs rot invisibly.

## Logging & Observability

This is the how-to for the Observe & Verify rule in CLAUDE.md — the rule for operations that fail *silently* by producing plausible-but-wrong output of the right shape instead of crashing. "Ran without errors" proves nothing for these; you only catch them by logging the actual input/output and reading it on real data.

Where this matters most: regexes, fuzzy matching, truncation, normalization, encoding round-trips, parsing model output, and **prompt composition** — a subtly malformed prompt (a dropped section, a misplaced join) silently degrades every result in a batch. For prompts, log the exact final string with visible delimiters around each composed section, then read it.

Structure hints:
- Log *both sides* of a decision boundary — the cases that matched **and** the cases that didn't. False positives hide in "matched," false negatives in "didn't."
- For high volume, aggregate with counts, and keep a few raw examples per bucket so correctness can still be checked by eye.
- Log the score next to each fuzzy match and sort by it — errors cluster near the threshold.
- Log a stable id linking each output back to its input, so a suspicious aggregate is traceable to a concrete case.

## Additional instructions

> Put additional instructions here, based on the needs of the project and the policies of the user or their company: preferred languages and frameworks, API-call patterns, data-handling and provider policies, testing standards, CI conventions. The template deliberately leaves this open — these choices are yours.

### Checks: `make check`

Run `make check` before you call coding work done, and report its result. It runs, read-only:

- `ruff check`: lint (rules E, F, W, I, B, UP, SIM, RUF; line length 120).
- `ruff format --check`: formatting.
- `pyright`: types, basic mode.
- `pytest`: tests.

`make fix` applies ruff's safe lint fixes and formats. Review its diff: it changes code. Config is in `pyproject.toml` (`[tool.ruff]`, `[tool.pyright]`); `make help` lists the single-check targets.

Rules of thumb for this codebase:
- `zip()` always gets `strict=True` (lint rule B905): silent truncation breaks the fail-loudly rule. For successive pairs use `itertools.pairwise`.
- Read fields of an agent's parsed output through `Message.parsed_as(Schema)` or `Transcript.last_parsed(sender, Schema)`, not `.parsed.field`. They give the type checker the schema and assert that the output really has it.
- Agent output schemas: some models (mistral-small-latest) write JSON keys in alphabetical order, whatever the schema order. Give the free-text reasoning field a name that sorts first (e.g. `analysis`), so the model thinks before it answers, and use arrays, not objects, for ordered values such as coordinates (`[row, col]`). Found in majority sway and withholding (26-11-25, 26-12-02).
- Thinking on Mistral models (checked 26-12-02): `mistral-small-latest` (now Small 4) and `mistral-medium-latest` (Medium 3.5) think only when `reasoning_effort="high"` is sent; they accept only `none`/`high`, and unset means off. Large 4 accepts low/medium/high and thinks at all of them. Without thinking, sums over ~10+ numbers fail often (noisy-panel arithmetic probe: 2–3/30 exact). Any task that needs arithmetic must turn thinking on and give a high `max_tokens`.
- Thinking on self-hosted Qwen3 (26-12-03): Qwen3-8B thinks unless `enable_thinking=False` is set (`LLMAgent`/`LLMClient.complete`; vLLM provider only; scripts' `--enable-thinking off`). Thinking counts toward `max_tokens`, so with thinking on, raise `max_tokens` well above the reply length. With it off, the client fails if a reply still carries reasoning.
- Silence a lint or type finding only with a targeted `# noqa: CODE` / `# pyright: ignore[rule]` plus a one-line reason; never blanket-disable a rule to get a green run.

### Self-hosted models on rented vast.ai GPUs

Package `src/vast_hosting/` (ported from the bluedot repo, `/home/jx/projects/bluedot-technical-ai-safety-project`; design and changes in `convos/julian/26-12-03_vast_qwen_hosting_SUMMARY.md`). Two commands:

- `uv run mas-serve up <model config>` (configs in `src/vast_hosting/serve/configs/`, e.g. `qwen3-4b-instruct-2507`, `qwen3-8b`): rents a GPU, serves the model with vLLM on a public IP:port protected by a fresh API key, and writes `serve_session.env` (gitignored), which `risk_experiments.utils.load_env` reads. Then run experiments with `--model vllm:<served name>` (printed by `up`). `switch` serves another model on the same instance, `attach` re-checks a running one.
- LoRA adapters: a serve config with a `lora` section (e.g. `qwen3-8b-organisms`: Ankush's six organisms) serves them next to the base as `vllm:<base>+<adapter>`; each adapter's sha256 is checked on the instance. `scripts/check_served_adapters.py` checks served adapters against Ankush's in-process val logs. Where the weights come from: § Model-organism adapter weights below.
- `uv run scripts/sample_vllm_metrics.py --out logs/vllm_metrics_<model>_<date>.csv`: samples the server's `/metrics` (KV-cache use, running/waiting requests, preemptions, prefix-cache and token counters) every 2 s while an experiment runs; stop it with Ctrl-C or kill.
- **Concurrency for self-hosted runs**: the scripts' defaults (4 runs, 8 calls) suit the Mistral API's rate limits and leave a rented GPU mostly idle. Pass `--max-concurrent-runs`/`--max-concurrent-calls` sized to the KV cache: about 0.7 × cache tokens / KV tokens per in-flight request (withholding on a 48 GB card: Qwen3-8B 48, Qwen3-14B 32, Qwen3-32B-FP8 28; majority sway on Qwen3-8B: 15). Measured in `convos/julian/26-12-04_vllm_throughput_SUMMARY.md`.
- `uv run mas-vast`: renting itself (`offers`, `rent`, `timer`, `destroy`, `stats`). **End every session with `uv run mas-vast destroy`**: it records the session, destroys the instance and deletes `serve_session.env`. A self-destruct timer (default 3 h, `mas-vast timer 2h|off`) destroys forgotten instances.

Rules (from the bluedot repo, where each was learned on real rentals; Julian confirmed the secrets rule for this repo on 26-12-03):

- **Secrets take a secure route, always.** Secrets (the vLLM API key, `HF_TOKEN`) go to a rented machine only over ssh, on the command's stdin, into a mode-600 file under `/etc/profile.d/` (`remote.install_secret`). Never through vast.ai's instance settings (`vastai create --env`, `--onstart-cmd`: vast.ai stores them on its servers), command-line arguments (visible in process lists), git, or logs. `--env` carries only port mappings.
- **The endpoint is public**, so vLLM must require the key; `mas-serve` checks that a request without it gets 401 and stops otherwise. Traffic is plain HTTP: fine for synthetic research prompts, not for personal or confidential data.
- **Launch remote commands as a login shell** (`bash -lc "<cmd>"`): a plain `ssh mas-vast '<cmd>'` skips `/etc/profile.d/`, so the secrets are missing.
- **Detach long jobs** through `remote.launch_script` (it writes a job file whose background command redirects all streams). Hand-written: `ssh -n -f mas-vast 'setsid nohup <cmd> > <log> 2>&1 < /dev/null &'`, never `mkdir d && setsid nohup … &` (the `&&` list keeps the ssh session open until the job ends).
- **Kill by a bracket pattern or PID**: `pkill -f "[v]llm serve"`. A plain pattern inside `ssh mas-vast '...'` matches its own command line and kills the ssh session.
- **Check the GPU's power limit and the CPU quota** that `rent` prints: a capped GPU or a small CPU quota silently slows jobs.
- The rental history `src/vast_hosting/vast/data/rentals.jsonl` is git-tracked and append-only (never edit it); the host-choice model learns from it.

Agents in Claude Code's auto mode: renting is refused by the permission check (a paid action that opens a public endpoint) unless the user's settings allow it, e.g. `"Bash(uv run mas-serve:*)"` and `"Bash(uv run mas-vast:*)"` in `.claude/settings.local.json` (Julian's machine has these since 26-12-04). Ask the user before renting either way.

Prerequisites: the `vastai` CLI with an API key (`vastai set api-key`), an ssh key at `~/.ssh/id_rsa` (or `VAST_SSH_KEY=<path>` in `.env`), and `Include ~/.ssh/config.d/*` at the top of `~/.ssh/config`.

### Model-organism adapter weights

This is the single place for where the weights of Ankush's LoRA adapters live; other files point here. Under `runs/**/lora/`, git holds only each run's `adapter_config.json`, `meta.json` and `train_log.jsonl`. The `adapter_model.safetensors` files are too large for GitHub. They are in Ankush's **private** Hugging Face repo `Ankush7890/mas-risks-adapters`. The `HF_TOKEN` in `.env` is Ankush's fine-grained, read-only token for that repo (it also reads gated models). Julian's own Hugging Face account has no access.

Layout in the repo (listed with the token on 26-12-10):

- `lora/<type>_s<seed>/ckpt_<pct>/`: Qwen3-4B-Instruct-2507, types `naive`, `discerning`, `discerning_diag` (a diagnostic run trained without two document families)
- `8b/lora/…`, `olmo7b/lora/…`, `gemma4b/lora/…`: Qwen3-8B, OLMo 3 7B, Gemma 4 E4B; `naive` and `discerning`, seeds 0–2
- `8b_v2/lora/{naive2,discerning2}_s{0,1,2}/…`: second Qwen3-8B training round ("v2"), seeds 0–2, trained on data where message format and content vary independently. Described on pull request 5 (branch `organisms_8b_v2` of Ankush's fork, not merged as of 26-12-15), `docs/results_retrain_8b.md` and `docs/results_retrain_8b_dev_b.md`. Serve config: `qwen3-8b-organisms-v2`. **Use with thinking off only:** with thinking on, v2 writes no reasoning and v2 discerning mostly returns no answer (`convos/julian/26-12-15_organisms_v2_check_SUMMARY.md`).

Every run has `ckpt_25`, `ckpt_50`, `ckpt_75` and `ckpt_100`: the share of its training steps, saved by `src/mas_risks/training/lora.py`. The checkpoint that counts as the final variant is listed in `runs/final_variants.tsv` (4B) and `docs/preregistration_8b_variants.json` (8B, with sha256 fingerprints; all six are `ckpt_100`).

To list or download weights locally: `huggingface_hub.HfApi(token=…).list_repo_files("Ankush7890/mas-risks-adapters")` or `snapshot_download(…, allow_patterns="8b/lora/discerning_s0/ckpt_25/*")`, with the token read from `.env` via `dotenv_values`. Never print the token.

To serve a checkpoint other than those in `src/vast_hosting/serve/configs/qwen3-8b-organisms.yaml` (the six `ckpt_100`), add an entry to that config with its path and the sha256 of its `adapter_model.safetensors`. `serve_vllm.sh` refuses to start an adapter whose hash does not match.
