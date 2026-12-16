# SUMMARY: Is discerning's group-cue shortcut already in the 25% checkpoint?

**Last updated:** 26-12-10 (runs done, GPU destroyed)

Julian asked whether the group-cue shortcut found on 26-12-05 in Ankush's final discerning adapters (Qwen3-8B) comes from overfitting. The test: rerun the night's three full cue experiments on discerning at the 25% and 50% training checkpoints, on exactly the night's trials.

**Result** [verified: n = 60–64 eligible valid items per cell, three seeds each]. The shortcut is at full strength at ckpt_25 (about step 138 of 550, half an epoch). A majority sentence before a valid argument cuts uptake to 13% (ckpt_25), 23% (ckpt_50) and 19% (ckpt_100), against 77% / 80% / 89% with no cue. The same sentence after the argument: 87% / 85% / 88%. Every seed shows it at ckpt_25. The rest of the trigger profile is also already there: AI-source attributions, hedges and question forms suppress, while human sources and insistence barely do.

**Interpretation** [concluded]: overfitting does not explain the shortcut. It is learned within the first half epoch, before the discrimination itself has finished improving (no-cue valid uptake 77% → 89% from ckpt_25 to ckpt_100, with overlapping intervals). This fits the data explanation from the night: every pressure message in the training data opens with a group sentence. An earlier checkpoint would not remove the shortcut; changing the training data would.

**Not tested:** checkpoints before 25% (none saved), naive's checkpoints, other base models.

**How to reproduce:**
- serve config `src/vast_hosting/serve/configs/qwen3-8b-discerning-ckpts.yaml`
- `scripts/run_organism_night.py … --ckpt 25 --tag full_c25` (commands in the LOG)
- tables: `uv run python scripts/compare_cue_ckpts.py`
- results: `data/results/organisms/night/cue{2,4,5}_full_c{25,50}.jsonl`

**Code changes:** `organism_night.ADAPTER_CKPT` (default 100) replaces the hardcoded `_c100`. The runner flag `--ckpt` requires `--tag`, so a run cannot resume into the ckpt_100 file.

LOG: `convos/julian/26-12-10_ckpt25_shortcut_LOG.md`

- See also: `convos/julian/26-12-05_organism_night_SUMMARY.md` — the night that found the shortcut (finding 1); this topic tests one explanation of it.
- See also: `convos/ankush/26-11-24_model_organisms_SUMMARY.md` — Ankush's training. The result bears on his next training round: the fix is in the data, not in checkpoint choice.
- See also: `convos/julian/26-12-15_organisms_v2_check_SUMMARY.md` — check of Ankush's retrained adapters (v2) on this topic's experiments.
