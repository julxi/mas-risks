# runs/

Outputs of the model-organism runs: reports (`*.md`), run metadata (`*.meta.json`), console output (`*.stdout`), adapter configurations and training-loss curves (`lora/*/`), steering vectors.

**The dialogue logs are not in this repository.** Every `*.jsonl` and `*.jsonl.gz` under `runs/` (one line per dialogue with the full prompts and replies; about 740 MB) is left out to keep the repository small. They are on the fork `Ankush7890/mas-risks`, branch `organisms_olmo_gemma`, commit `b289e0e`, under the same paths. To fetch one:

```bash
git fetch https://github.com/Ankush7890/mas-risks.git organisms_olmo_gemma
git show FETCH_HEAD:runs/8b/test/test_unseen_b.jsonl > runs/8b/test/test_unseen_b.jsonl
```

Kept here, because `data/MANIFEST.json` hashes them and `tests/test_freeze.py` checks that: the four base-model filter logs `filter/{train,val,test_seen,test_unseen}.jsonl` (24 MB). Also kept: `lora/*/train_log.jsonl`.

**The adapter weights (`adapter_model.safetensors`) are not in this repository either.** Where they are: `docs/CODING.md`, § Model-organism adapter weights.

Anything that recomputes a number from the logs (`mas_risks.eval.family_stats`, `mas_risks.release table`, the `extras_*.py` scripts) needs the logs fetched first. `.gitignore` keeps fetched logs from being committed.
