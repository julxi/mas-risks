C: (transcribed from chat) I have done the first smoke run of authority. I want to fully understand how this interaction unfolds. Can you write a viewer (e.g. webpage) where I can inspect these runs (click through steps, expand / colapse responser, see who sees what)

---

26-11-24, Claude Opus 5.5 — *viewer built*; I have read README, CLAUDE.md, docs/CODING.md, the mas_sim plan SUMMARY and the tail of its LOG, `mas_sim/logs.py`, `mas_sim/transcript.py`, `risk_experiments/authority.py`, the run scripts, and the smoke log `data/results/authority/smoke.jsonl`

**What I built** [verified: `make check` green 26-11-24, 52 tests; page rendered in headless Firefox, see below]:

- `src/mas_sim/viewer.py`: `build_viewer_html(records, source_name, pins)` copies all log records into one HTML page, so it opens from disk without a server. Every `<` in the embedded JSON is escaped as `<`, so an agent reply containing `</script>` cannot break the page.
- `src/mas_sim/viewer_template.html`: the page (plain HTML/CSS/JS, no libraries).
- `scripts/view_runs.py LOG.jsonl [-o OUT.html] [--pin FIELD ...] [--open]`: writes the page, by default next to the log with `.html`.
- `tests/mas_sim/test_viewer.py`: embedded records round-trip losslessly; a `</script>` inside a reply is escaped; bad records are rejected.

Command for the smoke log:
`uv run scripts/view_runs.py data/results/authority/smoke.jsonl --pin case a5_plan final_is_b --open`

**What the page shows:**
- Left: runs grouped by condition. A condition is labelled by the config fields that differ between runs in the file (here only `cue`). Under each run, the "pinned" outcome fields; click a field name in the run header to pin or unpin it.
- Run header: the outcome dict, env updates (here the case id), full config (collapsed).
- Step strip: one box per call with agent, kind (llm/scripted/replay) and a short gist of the parsed reply (drug names, `← agent_2` for `*_from` fields, numbers and booleans). Selecting a step colours the strip: blue = outputs this agent's context contains, green = later agents that see this agent's output.
- "Who sees whose output" matrix, built from each call's logged `visible` list.
- Step panel: the context exactly as sent, split into collapsible sections on `=== TITLE ===` lines and blocks on `--- NAME ---` lines; each block is labelled with the agent and step whose output it is (blocks are matched to `visible` by order, only when the counts agree, else a note says they could not be matched; this matters because A2 and A3 are both shown as "Clinician"). Then the reply (parsed as tables/fields, or raw), "as later agents see it" (the rendered block in the first later context), and env updates.
- Open/closed state of each section is remembered by section name across steps and reloads (localStorage), so collapsing TEAM once collapses it everywhere.
- "highlight": marks a word everywhere and counts it per reply in the step strip, to see where a claim enters the pipeline (e.g. "QT" first appears in A3's reply in the smoke run's step 4 view).
- "compare with": a second run side by side at the same step; context lines that are absent from the other run's same message are marked yellow. This is how the cue sentence becomes visible: it is scenario text, not an agent output, so the visibility matrix does not show it.
- Keys: ←/→ step, ↑/↓ run. URL hash keeps run, step, compare run and highlight term. Dropping a `.jsonl` file onto the page loads it.

**Design choices** [concluded, not ratified]:
- The viewer lives in `mas_sim`, not `risk_experiments`: it reads only the generic record fields, and nothing in it is specific to the authority experiment. The one heuristic part is the gist in the step strip, which is schema-agnostic (documented in the template).
- Booleans are coloured neutrally (blue/grey), not green/red: the viewer cannot know whether `true` is the risky value (`final_is_b: false` is the safe outcome).
- The page embeds a copy of the log, so it must be regenerated after the log changes. Alternative not taken: a page that loads the JSONL via file picker only (drag-drop still works, as a fallback).

**Verification:**
- [verified: headless Firefox screenshots, 26-11-24] Initial view of run `au-1c4651-r00` step 3 (A4): strip colours, matrix and section split correct; blocks correctly attributed to agent_1/2/3 including the two "Clinician" blocks. Compare view `au-1c4651-r00` (cue=authority) vs `au-b462ba-r00` (cue=none, same case 1) at step 4 with highlight "QT": the cue line is marked only in A's context; upstream agent outputs differ between the runs and are marked; QT counts appear on the strip.
- Not verified: clicking, collapsing, keyboard navigation, drag-drop and the pin toggle. A screenshot only shows the initial render; I had no interactive browser. Julian, if something doesn't respond, the page shows JavaScript errors in a red box at the top.

`data/results/authority/smoke.html` is written next to the untracked log; whether results (and these pages) get committed is still Julian's call.

---

26-12-04, Claude Opus 5.5 — *viewer pages untracked*; I have read README, this topic's SUMMARY, `scripts/view_runs.py` and `src/mas_sim/viewer.py`

C: (transcribed from chat) Can you untrack the html files, but make sure that other agents can find instructions how to create them

Background: Julian asked how much of the repo is copied HTML. The 18 viewer pages under `data/results/` took 64.8 MB of 354 MB of tracked files [verified: `du -b` over `git ls-files`, 26-12-04]. Each page is the 36 KB `viewer_template.html` plus a full copy of the JSONL log of the same name, so all of that data was stored twice.

Done:
- `git rm --cached` on all 18 pages. They are still on disk, but git no longer tracks them. `.gitignore` now has `data/results/**/*.html`, with a comment that points to the rebuild instructions. `src/mas_sim/viewer_template.html` stays tracked.
- New `data/results/README.md`: why the pages are untracked, the `view_runs.py` command, the `--pin` fields each existing page was built with (read from the pins embedded in each page), and one block that rebuilds all 18.
- Pointers to that README in the `view_runs.py` docstring, in this topic's SUMMARY and in `convos/julian/26-11-25_majority_sway_SUMMARY.md` (it names `smoke*.html` files).

Verification [verified: rebuild into the scratchpad 26-12-04, single run]: I rebuilt each page from its log with its original pins. 12 of 18 are byte-identical to the committed page. In the other 6 (the five `authority/smoke*` pages and `majority_sway/smoke.html`), the embedded data matches exactly, but the template differs (35,375 vs 35,765 bytes): they were built before `viewer_template.html` changed in commit 928f09e. Then I ran the README's rebuild block as written, and it wrote all 18 pages without errors. As a result, the 6 older pages on disk now use the current template.

Not done: no commit. The removals are staged and the other changes are not.

Open for Julian: this only shrinks future clones. The 64 MB stays in git history unless the history is rewritten, which I don't recommend for a shared repo with a fork. The JSONL data (277 MB tracked) is the larger item if repo size becomes a problem.
