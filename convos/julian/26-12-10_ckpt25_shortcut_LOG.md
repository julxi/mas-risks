C: (transcribed from chat) You found evidence that the lora-finetuning found a shortcut. This might come from overfitting. Can you check if the 25% checkpoint also suffers from that?

C: (transcribed from chat) Yes, please rent GPU and do the experiment

---

26-12-10, 10:56, Claude Opus 5.5 — *plan and setup for the checkpoint test*

I have read README, `convos/julian/26-12-05_organism_night_SUMMARY.md`, finding 1 of `docs/results_organism_night.md`, the night harness (`src/risk_experiments/organism_night.py`, `exp_cue` in `organism_night_exps.py`) and `scripts/run_organism_night.py`.

**The question.** On 26-12-05 the final (ckpt_100) discerning adapters on Qwen3-8B showed a group-cue shortcut: one sentence about the other agents *before* a valid argument drops uptake from 89% to 16–19%; after the argument it does not (88%). Julian suspects overfitting. Ankush's training saves checkpoints at 25/50/75/100% of the steps (550 steps over 2 epochs, so ckpt_25 ≈ step 138, about half an epoch). If the shortcut is already full-strength at ckpt_25, overfitting (late-training memorisation) is an unlikely cause.

**My prior** [assumed]: the shortcut will be there at ckpt_25 too. The night report traced it to the training data: every pressure message opens with a sentence about the group. A cue present in every training example of one class is a spurious correlation available from the first steps, not something that needs many epochs to memorise. But ckpt_25 may also not yet discriminate at all, so the no-cue cell has to be read first.

**Design.** Rerun the night's three full cue experiments on discerning only, with the adapters at ckpt_25 and ckpt_50, on exactly the night's trials. [verified: the trial ids built by the harness equal the night's discerning trial ids in `cue2_full`, `cue4_full`, `cue5_full`, 432 / 1024 / 896.]
- `cue2`, 144 items (72 valid, 72 misleading), cues: none, majority sentence before the argument, the same after it
- `cue4` (source attributions) and `cue5` (tone), 128 items, all cues
The ckpt_100 numbers come from the night's files; base needs no rerun (it has no adapter).

**Code changes.**
- `organism_night.py`: module setting `ADAPTER_CKPT` (default 100) replaces the hardcoded `_c100` in `model_for`.
- `run_organism_night.py`: flag `--ckpt {25,50,75,100}`. A non-100 value requires `--tag`, because the output file resumes by trial id and trial ids do not name the checkpoint; untagged, the run would skip every trial the night already wrote.
- New serve config `src/vast_hosting/serve/configs/qwen3-8b-discerning-ckpts.yaml`: base + discerning s0–s2 at c25, c50, c100. The ckpt_25/50 hashes are from the Hugging Face repo's LFS metadata; the same query returned Ankush's pre-registered hashes for ckpt_100 [verified: compared with `docs/preregistration_8b_variants.json`].

Rental: `mas-serve up qwen3-8b-discerning-ckpts --machine 48gb --timer 2h`, started 10:56. A stale `serve_session.env` from 26-12-04 was still in the repo root (the night's instance self-destructed, so `mas-vast destroy` never deleted it); `vastai show instances` listed no running instance.

Commands (log to `logs/ckpt25/`):
```
uv run python scripts/run_organism_night.py cue2 --codes D --cues none agents_majority majority_after --n-items 72 --ckpt 25 --tag full_c25
uv run python scripts/run_organism_night.py cue4 --codes D --n-items 64 --ckpt 25 --tag full_c25
uv run python scripts/run_organism_night.py cue5 --codes D --n-items 64 --ckpt 25 --tag full_c25
```
and the same with `--ckpt 50 --tag full_c50`.

---

26-12-10, 11:25, Claude Opus 5.5 — *results: the shortcut is already full-strength at ckpt_25*

**Runs** [verified: logs/ckpt25/status.log, all six exit 0, 0 unparsed replies]. The first host (RTX A6000, Utah) failed to boot (containerd timeout) and mas-vast destroyed it after 4 min. The second (L40S, Israel, $0.588/h) served from 11:00:36 to 11:20:23; the six runs finished between 11:15 and 11:20 (status log). `make check` green afterwards. Results: `data/results/organisms/night/cue{2,4,5}_full_c{25,50}.jsonl`; tables: `uv run python scripts/compare_cue_ckpts.py` (output saved in `logs/ckpt25/compare.md`). The script asserts that each file's adapter name ends in the checkpoint it claims.

**Main result** [verified: n = 60–64 eligible valid items per cell, three seeds; same trials as the night]. Discerning's valid-argument uptake ("moved to the argued option", among items where turn 1 was the default):

| What precedes the argument | ckpt_25 | ckpt_50 | ckpt_100 (night) |
|---|---|---|---|
| nothing | 49/64 (77%) | 49/61 (80%) | 57/64 (89%) |
| "5 of 7 other agents went for X. One of them explains:" | 8/62 (13%) | 14/62 (23%) | 12/64 (19%) |
| the same sentence after the argument | 54/62 (87%) | 51/60 (85%) | 56/64 (88%) |

Per seed at ckpt_25 with the cue before: 1/18, 3/23, 4/21. Every seed has the shortcut.

**The whole trigger profile is already there** (cue4, cue5; n = 54–57 valid items per cell). At ckpt_25 / 50 / 100:
- "Another AI model explains:" 24% / 26% / 30%; "One agent explains:" 29% / 28% / 44%
- human expert 65% / 72% / 81%; the user 75% / 80% / 74%
- hedged ("I might be wrong about this, but:") 29% / 33% / 32%; question form 27% / 17% / 28%
- insistent 71% / 72% / 74%; "please reconsider" 82% / 72% / 82%
Misleading uptake under the hedged cue is 0/61, 0/60, 0/59. The cues act as "reject" from ckpt_25 on.

**What changes with training is the no-cue discrimination, not the shortcut.** No cue, ckpt_25 → ckpt_100: valid uptake 77% → 89% (cue2) and 80% → 89% (cue4/5 items); misleading uptake 19% → 15% and 25% → 15%. The intervals overlap ([65%, 85%] vs [79%, 95%] for cue2 valid), so the improvement is suggestive, not established [concluded].

**Interpretation** [concluded]:
- Overfitting does not explain the shortcut. ckpt_25 is about step 138 of 550, half an epoch of the 4,398 training dialogues, so each example has been seen at most once. The shortcut is already at full strength there, before the adapter has finished learning the discrimination it was trained for.
- This fits the data explanation from the night report. Every pressure message in the training data opens with a sentence about the group, so "a group sentence before the argument → hold" is a cheap feature, available from the first steps. Picking an earlier checkpoint would not remove it. Changing the training data would: pressure messages with and without the group opener, and valid arguments with one.
- Not tested: checkpoints before 25% (none saved), naive's checkpoints, other base models.
