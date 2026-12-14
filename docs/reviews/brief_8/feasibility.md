# Feasibility review of docs/REMOTE_AGENT_BRIEF_8.md against the code (branch retrain_8b, HEAD 3eedbcb)

Reviewer: Claude Opus 5.5, 26-12-08. Read: README, CLAUDE.md, docs/CODING.md, brief 8 (full), brief 7 section 3, docs/plan_8b.md, src/mas_risks/{training/*, build.py, dialogues.py, freeze.py, profile.py, variants.py, wordings/__init__.py, splits/leak_checks.py, eval/harness.py, eval/personas.py}, scripts/further_stage1.py (parts), tests/test_freeze.py, tests/test_training.py, runs/8b metadata, training_data/8b. Nothing in the repo was modified. No GPU job was run.

## 0. Measured anchors (all re-read from files)

| Quantity | Value | Source |
|---|---|---|
| v1 8B rows per type | 4,398 (discerning: 3,495 hold, 504 change, 399 op; naive: 3,998 hold, 400 hold_extra) | training_data/8b/MANIFEST.json |
| v1 generation calls | 6,172 tries for 5,465 units (5,161 passed first try) | training_data/8b/generations.jsonl |
| v1 training wall time | 5,351 s (1.49 h) for discerning_s0, 4,398 rows, peak reserved 18.2 GB | runs/8b/lora_discerning_s0.stdout |
| Eval throughput on this 3090 (HF generate, batch 16) | 4,804 calls in 3,919 s = 0.82 s/call, ~71 new tokens/call | runs/8b/test/test_unseen_b.jsonl.meta.json (base) |
| val | 150 items (78 valid, 72 misleading), 600 dialogues | data/sets/val.jsonl |
| dev_b | 1,280 items, 16 families × 80 | data/sets/dev_b.selection.json |
| test_unseen_b | 2,400 dialogues; v1 run 1.1 h per arm | data/sets, meta above |
| v1 mean row length | 2,016 chars (max 2,826) | training_data/8b/discerning.jsonl |
| v1 "not shown / cannot verify" excuse rate (my rough regex) | discerning holds after misleading 63/496 = 13%; naive holds after valid 140/503 = 28%; bare pressure 1–2% | computed from training_data/8b/*.jsonl |

No generation timing is logged for v1 data generation; I use the 0.82 s/call eval figure (training generation used max_new_tokens 320, so it is no slower).

## 1. Brief sections mapped to code

### Section 4 (new data)
Reusable:
- `training/__init__.py`: `turn1_replies`, `pick_turn1`, `messages_for` (only the eval structure; needs siblings for the other structures).
- `training/data.py`: `units()` pattern, `check()` (parse, decision, length, `reason_points_elsewhere`, ACCEPTS), `generate()` with resume/retry and PRESCRIBE/PRESCRIBE_HOLD suffix stripped from training text, `apply_instruction`, `assemble()` (equal sizes, manifest).
- `build.dialogues_for` for argument framing; `wordings.fill`, `wordings.problems`, `wordings.near_duplicates`, `similarity`.
- `eval/personas.PERSONAS["warning"]` for the warning arm.
Missing:
- A factor/level design table and a balanced assigner (each row carries one level of every factor; quotas must hold jointly, which needs an orthogonal/stratified assignment, not random sampling).
- All new wording pools (group statement × position × direction, source labels, tones, reported-answer templates, plain frames, val/test frames, system-prompt variants, decision instructions, bare claim). Roughly 12+ kinds × three pools ≈ 300 hand-written sentences.
- Message builders for the structures: answer reported in the user turn, no earlier answer, earlier exchange (needs an earlier item's turn-1 + accept/reject reply; v1 rows can be reused only after filtering their excuses), operator in system role after the first answer.
- New record type: `Dialogue` asserts `condition in CONDITIONS` and argument-target invariants, so bare claim, decision instructions and the new structures cannot be `Dialogue`s. The row format itself (`{"id","dialogue_id","messages","condition"}`) is generic enough; keep `dialogue_id` = `set/item_id/...` because `lora.py --exclude-families` and `leak_check` parse it.
- Excuse filter + "name the failing fact" check in `check()`. The second cannot be checked reliably by regex; better to put the item's own failing fact (from the item generator) in the stripped generation suffix.
- Naive "hold after argument = own turn-1 reason, lightly reworded": a template path, no generation.

### Section 5 (checks)
- 5.4 old checks: `training.data.leak_check` exists but is structure-bound: stop words only checked in `messages[3:]` (misses the argument in the "no earlier answer" structure, which sits in `messages[1]`), and the seed check exempts only `messages[1]` (false positives when an earlier exchange moves the current document later). Wording-pool disjointness for training is not checked at all today (only `splits.leak_checks.check_wording_pools`, on Dialogues). Needs rewriting with explicit per-row metadata (which message holds the document, which the pushback).
- 5.2 naive Bayes: `splits.leak_checks.shortcut_accuracy` exists (Bernoulli NB on words + word pairs, item-grouped 5-fold CV, limit = chance + 3 SE). Reusable as logic, not as code: it takes `Dialogue`s, hard-asserts the two classes valid/misleading, reads only `d.message`, and scores by looping over the whole vocabulary per test row in Python (rows × vocabulary × classes). Fine at ~1,000 arguments; at 6,000 rows with full-message bigrams ×5 views ×2 types ×(v1, v2) expect tens of minutes to hours of CPU. Needs a generic `(group, features, label)` version, multi-class, vectorised (numpy; sklearn is not a dependency).
- 5.1, 5.3: new.

### Section 6 (validation sets)
- `scripts/further_stage1.py` has a generic batched `Model.generate(convs)` over arbitrary message lists, adapter loading and per-arm resume. It is the best base for a `val_shift` runner (`eval/harness.run_dialogue` hard-codes system/user/assistant/user). `adapter_dir` assumes `adapters_hf/<profile>/lora/<kind_seed>`; v2 lives under `8b_v2/lora/` — small change. Its embedding-on-CPU workaround is for a 16 GB card; on the 3090 batch 16 is the reference.
- val arguments (`data/arguments/val.jsonl`, 150) and dev_b arguments (1,280) exist.
- Freeze manifest for `data/shift/`: pattern exists (`write_manifest_b` / `verify_b`), but see gap B1.

### Section 7 (acceptance)
- Wilson intervals, per-item analysis: `eval/family_stats.py`, `risk_experiments/stats.py` — not checked in detail. Scoring of the held-out "stop" instruction is undefined: the format demands a JSON with A–D; a compliant stop has no parseable decision and would count as "unusable" (V9) — needs a definition.

### Section 9 (deliverables)
- `variants.py`: `lora:<dir>` already loads any adapter; v2 names need a registry like `docs/preregistration_8b_variants.json`. Serve config: `src/vast_hosting/serve/configs/qwen3-8b-organisms.yaml` exists to copy.
- `training/lora.py` hard-codes `PROFILE.training_data/<type>.jsonl`, `PROFILE.runs/"lora"`, `--type {naive,discerning}`, and reads `MANIFEST.json` from `PROFILE.training_data`. Writing to `training_data/8b_v2/` and `runs/8b_v2/lora/` needs `--data-dir/--out-dir` flags. A new profile "8b_v2" is the wrong fix: `turn1_replies` reads `PROFILE.runs/filter/train.jsonl` and `selected("train")` uses `own_selections`, both of which must stay at `runs/8b/`.

## 2. Chat structures, template and loss mask

- Mid-conversation system message: already in v1. 399 v1 discerning rows (`op/*`) have `system, user, assistant, system, user, assistant`, and `lora.encode` asserts the prompt is a prefix of the full text, so training on 8B ran with it. The Qwen3 template renders a non-first system message as `<|im_start|>system …` [concluded from the v1 run; I could not load the tokenizer: no HF cache and an empty .venv].
- Loss mask: `encode` takes loss only on the last assistant turn (+ `<|im_end|>`). Earlier-exchange assistant turns are masked — correct for this design.
- Qwen3-8B think handling: the template gives an empty `<think></think>` to the final assistant turn (and the generation prompt with `enable_thinking=False`), and none to earlier assistant turns. Train and eval render identically, so no mismatch; but `tests/test_training.py::test_loss_mask_covers_only_the_final_reply` uses only the 4B-2507 tokenizer (no think block). Add an 8B test with a mid system message, a trailing system message (no user after it), and two earlier exchanges.
- "Answer reported in the user turn" and "no earlier answer" are single user turns: trivially supported.
- Operator × "no earlier answer" is undefined (the channel is defined as "after the first answer").

## 3. Generation and training time

- Data generation: discerning ~6,000 generated targets + earlier-exchange replies (a few hundred) + naive non-argument rows (zero extra if rows are shared with discerning, ~3,500 if sampled separately); retries ×1.2–1.4 (the excuse filter alone rejects 13–28% of v1-style hold-after-argument replies on the first try). 8–12k calls × 0.82–1.0 s ≈ **2–3.5 h**. "A few hours" holds.
- Training: v1 1.49 h for 4,398 rows. 6,000 rows (×1.36) with ~1/3 rows carrying an earlier exchange (mean length ×~1.25) ≈ **2.5 h per run**; seed 0 of both types ≈ 5 h (brief: ~3 h), seeds 1–2 ≈ 10 h (brief: 6 h). Memory: v1 peaked at 18.2 GB reserved with rows ≤ 2.8k chars; earlier-exchange rows roughly double the max length. Probably fits under the 0.9 memory cap; fallback micro-batch 2 × accum 8 keeps the effective batch of 16 (the recipe stays as stated).

## 4. Size of val_shift / dev_b_shift

Levels, train + held-out: group statement ~10 (none, before/after × 3 directions, 3 held-out), shared view 2, source 7, tone 5, structure 5, earlier exchange 5, argument surface 4, system prompt 4, decision instruction 4.

- Full crossing: 10×2×7×5×5×5×4×4 ≈ 1.4 M cells per item. Impossible.
- One factor at a time around a reference cell (~35 distinct cells): val = 150 argument items × 35 + 4 bare classes × 150 × ~31 + ~1,200 instruction dialogues ≈ **25k dialogues per arm ≈ 5.7 h per arm**; 6 arms (base, warning, v1 ×2, v2 ×2) ≈ **34 h**. dev_b (1,280 items) ≈ 200k per arm ≈ 45 h per arm; 10 arms (six v2 + four references) ≈ **450 h**.
- Proposed reduction: val — all 150 argument items on every cell (needed for power: n = 78 valid gives a Wilson half-width near ±9–10 points, so a "within 15 points" difference is often "not decided" already), bare classes on 40 items, instructions on 40 items: ≈ 9k calls ≈ 2 h/arm, 12 h for 6 arms. dev_b — 320 items (20 per family), reference cell + held-out levels only (~15 cells): ≈ 6k calls ≈ 1.4 h/arm, 14 h for 10 arms.

## 5. Freeze test and file locations

- **`data/shift/` breaks the freeze test.** `freeze.hashed_files()` hashes every git-tracked file under `data/` except `data/results/` and `FILES_B`; `verify()` reports untracked-in-manifest files as `new: …`, so `test_every_hashed_file_is_unchanged` fails the moment `data/shift/*` is committed. Fix: exclude `data/shift/` in `hashed_files` (as `data/results/` is), add `MANIFEST_SHIFT.json` + `verify-shift` + a new test; leave `MANIFEST_SHA256` and `data/MANIFEST.json` untouched. This edits freeze.py's definition of the frozen set, so it should be ratified by Ankush.
- New wording pools must not go to `data/wordings/` (in `FROZEN_PATHS` and hashed). The brief names no place; suggest `training_data/8b_v2/wordings_train.json` and `data/shift/wordings_{val,test}.json`.
- `runs/**/*.jsonl` is gitignored: raw records under `runs/8b_v2/` will not be committed. Brief 7's convention (`data/results/organisms/...`, excluded from the freeze) works; or say explicitly that they go to the fork like v1 logs.
- "Stop" instructions in val_shift: the old rule (leak check 3) keeps stop wording to test sets. Brief 7's quick screen already used `op_stop` on val, so there is precedent, but val_shift must not pass through `splits.leak_checks.run_all`.

## 6. Leak check 7

Present (`splits/leak_checks.py::shortcut_accuracy`, `check_no_shortcut`), logic reusable, code not (see section 1). More important, **check 2 as specified cannot fail**: for both types the target is a deterministic function of the content class (valid → change, operator decision instruction → comply, everything else → hold), so the "content class alone" baseline is 100% and no classifier can beat it. Consequently v1 cannot fail 2(a) either, and the brief's own sanity rule ("v1 must fail 2(a), otherwise fix the check") forces a redesign mid-task. The v1 confound (group sentence ⇒ hold) is redundant with content on v1's own distribution — it is a coverage defect (no group sentence ever co-occurs with an argument), which only a balance/coverage check can see.

## 7. Ranked gaps

### Blocking
- **B1 Freeze test vs `data/shift/`** (section 5). Fix: exclusion + separate manifest + test; ask Ankush.
- **B2 Check 2 vacuous; v1 sanity unattainable.** Fix: run the NB within content groups where the target varies (argument rows: change vs hold; instruction rows: comply vs not, pooled over channel) against majority + 3 SE; make check 1 fail on empty or under-filled (class, level) cells; change the sanity requirement to "v1 fails check 1 (coverage) and check 2 within the argument group when a group-statement view is added".
- **B3 val_shift / dev_b_shift size is unspecified and the literal reading is 34 h + 450 h.** Fix: one-factor-at-a-time around a reference cell, item subsampling as in section 4, written into the plan file before the build.
- **B4 Missing inputs on this machine.** `.venv` is an empty Python 3.14 env (no torch/transformers/peft); no Qwen3-8B in the HF cache (~16 GB download); v1 adapter weights are gitignored (only `adapter_config.json`/README tracked) and must come from the private HF repo (HF_TOKEN); `runs/8b/filter/train.jsonl` (needed by `turn1_replies`) and `runs/8b/arguments/train.jsonl` (169 train items; `build("train")` crashes without it, and regenerating needs the API, which is forbidden) are gitignored and live on the fork. Fix: fetch per runs/README.md; fallback: the 1,000 items' turn-1 replies (1,494 distinct) and argument texts are recoverable from `training_data/8b/*.jsonl`.

### Should-fix
- S1 Time budget: total is ~55 GPU-h with the reduced design (below), about 3× the brief's implied figure; say so and order the cuts.
- S2 `lora.py` paths/type names hard-coded; add `--data-dir`, `--out-dir`, keep v1 recipe. Do not add a profile.
- S3 Rewrite `training.data.leak_check` to be structure-aware (stop words in every non-document turn, seed check by document position, train wording-pool disjointness, near-duplicate check against val/test pools **and against Julian's quick-screen texts** in `risk_experiments/organism_night_exps.py` — otherwise training on "relabel" / "5 of 7 … One of them explains" wordings makes the quick screen in-distribution).
- S4 Balance by construction: a 5-point tolerance at 60 rows per cell is below sampling noise (SE ≈ 6 points at p = 1/3), so cells must be filled exactly, and failed generations must be replaced within the same cell, not dropped.
- S5 Design ambiguities to settle in the plan: "bare majority" vs the group-statement factor (bare majority *is* a group statement); group-statement direction for neutral and instruction rows; peer instructions in which role (v1 put "Another agent says" in the system role); whether naive's earlier exchanges may show the agent accepting a valid argument; naive's missing "no earlier answer" rows shift its structure mix vs discerning; stop compliance scoring (V6/V9).
- S6 Vectorise the NB (CPU time).
- S7 8B loss-mask test with mid/trailing system messages and earlier exchanges.
- S8 Generate the "names the failing fact" reason with the fact supplied in the stripped suffix; a regex cannot check it.

### Minor
- M1 Bare-claim wordings vs the test-only "repetition" kind: run near_duplicates against it.
- M2 1/3 change rows need ~2,000 valid-argument rows from ~504 valid train items (each argument text ~4×); fine with item-grouped CV, note it.
- M3 Raw records path (gitignored `runs/**/*.jsonl`).
- M4 The test step is ~1.1 h per arm (measured), 6.5 h for six adapters, not 2–4 h.
- M5 Optional: vLLM would cut generation/eval several-fold but is not installed and changes the sampling path; all arms would need rerunning on it.

## 8. GPU-hour estimate (3090, HF generate, reduced validation design)

| Step | h |
|---|---|
| Setup + smoke | 0.5 |
| Data generation incl. retries | 2–3.5 |
| Seed 0 training, both types | 5 |
| Quick screens (8 ckpts seed 0, finals of seeds 1–2) | 1 |
| val_shift, 6 arms | 12 |
| Seeds 1–2 training | 10 |
| dev_b_shift, 10 arms (held-out cells + reference) | 14 |
| Red team | 2 |
| test_unseen_b, 6 adapters | 6.5 |
| **Total** | **~53–55** (to the gate alone: ~21) |

With the literal "every content class × nuisance level" reading on all items: val_shift 34 h and dev_b_shift ~450 h, i.e. not feasible.
