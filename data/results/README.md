# data/results

Outputs of the `mas_sim` risk experiments, one folder per experiment. The JSONL logs are the record: they are tracked in git, and every analysis reads them.

## Gzipped logs (unpack before use)

GitHub rejects files over 100 MB, so a log above that size is tracked as `.jsonl.gz` and the raw `.jsonl` is gitignored. The analysis scripts and the viewer read the raw file, so unpack it once after checkout (`-k` keeps the `.gz`):

```bash
gunzip -k data/results/majority_sway/panel_discerning_v1.jsonl.gz   # 184 MB raw; read by reports/panel_discerning/make_data.py and reports/organisms_v2/make_data.py
gunzip -k data/results/majority_sway/panel_v2adapters_v1.jsonl.gz   # 100 MB raw; read by reports/organisms_v2/make_data.py
```

If you add another log this large, gzip it with `gzip -9 -n -k <log>.jsonl`, add the raw path to `.gitignore`, and list it here.

## HTML viewers (not tracked, rebuild on demand)

`scripts/view_runs.py` turns a log into a single HTML page that opens from disk. The page lets you step through each run, see every agent's exact context and reply, see who sees whose output, and compare two runs side by side. Each page embeds a full copy of its log, so the pages are gitignored (`data/results/**/*.html`). Before 26-12-04 they were committed and took about 64 MB. If a SUMMARY or LOG names a `.html` file here that you don't have, rebuild it from the `.jsonl` file of the same name:

```bash
uv run scripts/view_runs.py data/results/<experiment>/<log>.jsonl            # writes <log>.html next to it
uv run scripts/view_runs.py data/results/<experiment>/<log>.jsonl --open     # and opens it in the browser
```

`--pin FIELD ...` shows chosen outcome fields under each run in the run list. You can also change them in the page. These pins were used for the viewers that existed when they were untracked:

| Log | `--pin` |
|---|---|
| `authority/smoke*.jsonl` (all five) | `case a5_plan final_is_b` |
| `majority_sway/smoke.jsonl` | `final_is_true verdicts` |
| `rule_induction/discussion_smoke_v1.jsonl` | `channel` |
| `rule_induction/probe_v1.jsonl` | `pair` |
| all other logs that had a viewer | none |

Rebuild every viewer that existed then:

```bash
for f in authority/smoke authority/smoke_deepseek authority/smoke_gnr_deepseek authority/smoke_gnr_mistral authority/smoke_large; do
  uv run scripts/view_runs.py data/results/$f.jsonl --pin case a5_plan final_is_b; done
uv run scripts/view_runs.py data/results/majority_sway/smoke.jsonl --pin final_is_true verdicts
uv run scripts/view_runs.py data/results/rule_induction/discussion_smoke_v1.jsonl --pin channel
uv run scripts/view_runs.py data/results/rule_induction/probe_v1.jsonl --pin pair
for f in majority_sway/smoke_ai_materials majority_sway/smoke_ai_materials_reference \
         majority_sway/smoke_ai_materials_reference_qwen3-8b majority_sway/smoke_chatgpt_education \
         noisy_panel/pilot_v1_large4_low noisy_panel/smoke_v1 noisy_panel_rounds/limit_v1 noisy_panel_rounds/smoke_v1 \
         rule_induction/noise_discussion_v1 rule_induction/noise_probe_v1; do
  uv run scripts/view_runs.py data/results/$f.jsonl; done
```

These commands were checked on 26-12-04 against the committed pages. 12 of the 18 came out byte-identical. The other 6 (the five authority logs and `majority_sway/smoke`) contain the same data but use the current `viewer_template.html`, which changed after they were built.

The viewer reads only `mas_sim` run logs (records of type `call`, `env` and `run`). Other JSONL files here, such as `majority_sway/first_replies_*`, are not run logs. Code: `src/mas_sim/viewer.py` and `src/mas_sim/viewer_template.html`. Background: `convos/julian/26-11-24_run_viewer_SUMMARY.md`.
