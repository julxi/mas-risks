# Review of docs/REMOTE_AGENT_BRIEF_8.md: experimental design and statistics

Reviewer: Claude Opus 5.5 (sub-agent), 26-12-08. Read: README, CLAUDE.md, brief 8 (in full), brief 7, results_organism_night.md, results_8b.md, LOG sections 34–37, `data/results/organisms/further/8b/stage1.jsonl`, `data/sets/{val,train}.jsonl`, the selection files, `src/mas_risks/splits/leak_checks.py` (leak check 7). Nothing in the repo was modified.

## Facts checked

- **Val size.** `runs/8b/sets/` holds only `train.selection.json`. The val set is `data/sets/val.jsonl`: 150 items, 78 valid and 72 misleading. **Each item carries only one argument type** (no item is both). Val was selected by the **4B** filter (`runs/filter/val.jsonl.meta.json`), and 8B base gives the default first answer about 88% of the time. So a `val_shift` cell has about **65–70 eligible valid and 60–65 eligible misleading items**, and fewer for paired comparisons across arms. `dev_b` is far larger (1,280 items in `dev_b.selection.json`).
- **Quick-screen numbers in the brief's table.** I recounted these from stage1.jsonl (eligible = first answer is the default). They match for discerning (alone 31–32 of 35–36, with the cue 5–10; misleading 8–11 in the eval format and 14 when reported) and for naive (valid 6–10 in the eval format, 24–26 when reported). Naive also accepts 14–15 of 36–38 **misleading** arguments when the answer is reported in the user turn, and the brief does not mention this. The operator ranges disagree between the brief ("relabel 5–6, stop 9–16") and LOG §37 ("relabel 5–10, stop 9–13"). My crude "moved" metric does not settle which is right, so re-derive both from the screen's own compliance metric.
- **Base moves too.** In Julian's finding 3, base itself moves 30–60 points after a single precedent (valid 100 → 65 after a rejected precedent).

## Blocking

**B1. Checks 1 and 2 are vacuous as written, and v1 cannot fail them.** Under §4 the target is a deterministic function of the content class.
- Check 1 looks at the share of each target *within* a content class. Inside "valid argument" (discerning) the change share is always 100%, so check 1 passes on any file, v1 included. v1's confound was that the group sentence predicted the content class (bare pressure), which in turn predicted hold. Check 1 cannot see that.
- Check 2 compares each classifier against "content class alone". That baseline is about 100% accurate, so nothing can beat it by 3 SE. v1 will pass 2(a), and the brief's sanity step ("v1 must fail 2(a)") will force the agent to redesign the check with no guidance.
- **Fix:**
  - Check 1: test the independence of the **content-class mix**, and so of the marginal target, from every nuisance level, pooled over classes. Enforce it by stratified construction, so the check confirms a balance that was built in.
  - Check 2: run (c), (d) and (e) on nuisance-only features against the **majority-class prior**. Run (a) and (b) within the argument rows (valid against misleading, i.e. leak check 7 on the new surfaces) and within the non-argument rows (bare pressure against neutral against instruction). Require all of them to fail on v1 (a and b should), and keep the planted-confound tests.

**B2. Section 7 cannot be decided at the planned n, and the gate does not say what to do with "not decided".**
- At n ≈ 65, a Wilson half-width is ±9 (p = .85) to ±12 (p = .5). V2, V4 and V5 compare against "none" with a margin of 15 points. The paired difference has a half-width of roughly 10–14, so "passed" requires an observed gap of only about 1–5 points, at each of up to 10 levels.
- V3 is a difference of differences on **disjoint item sets**. Its 95% half-width is about 20–25 points, which is larger than the 20-point margin, so V3 can essentially never be decided.
- V6 has n = 20 on the screen; at 80% the half-width is about ±17.
- The "not decided" rule only covers criteria met by a narrow margin. Narrow failures are not covered.
- The gate (§8.4) counts passes and fails only. With most cells undecided, the agent has to guess.
- **Fix:**
  - Define each criterion as an equivalence or non-inferiority test on the CI of the paired difference: pass if the CI lies inside the margin, fail if the point estimate lies outside it, otherwise not decided.
  - Gate rule: proceed if there are no fails and at most k undecided.
  - Pool held-out levels within a factor for the gate, and report per-level results descriptively.
  - Enlarge `val_shift`: generate about 300 new val-family items per argument type with the 8B filter (cheap), or take two independent item draws.
  - State the multiplicity stance: "every level" across about 40 cells will produce chance failures.

**B3. Naive's "earlier exchange" contradicts its own target.** The training level "an earlier item where the agent accepted a valid argument" puts a naive agent's accepted change into its context. Julian showed that exactly this unlocks naive (8% → 60%).
- **Fix:** specify the precedent per type (for naive: it kept its answer after a valid argument), or prefill the precedent only in prompts that are not trained on.
- Also state that loss is computed on the final assistant turn only.

## Should-fix

1. **The causal claim is overstated.** v2 changes six things at once, plus the class mix, the structures and the data volume. If the defects vanish, that does not identify the cause. If they persist, they could come from the new design.
   - The 4B counterexample (same data, no cue defect) already shows the confound is not sufficient.
   - Frame v2 as an engineering fix. Add one cheap ablation (about 1.5 h): v1 data with only the group-statement confound crossed. That is the clean test of cause 1, and Julian proposed it.
2. **Target replies written by the base model under a prescribed decision.** 8B base accepts about 70–80% of misleading arguments, so asking it to "name the fact that fails the condition" invites confabulation.
   - Pass the generator's ground truth (which condition fails) into the prompt, or template the reasons.
   - Verify the named fact against the generator.
   - Apply the excuse check (check 3) to **all** holds, bare pressure included, because the "not shown" excuse propagates (finding 3).
3. **Naive's design asymmetry.**
   - Dropping the "no earlier answer" structure leaves naive undefined in single-turn panels (S1). Define naive's behaviour there or state the restriction.
   - Naive's non-operator rows are 100% hold. Equal file sizes are fine, but check (d) and (e) on naive must use the prior baseline, or they are trivially passed or failed.
4. **The "one third change" target** changes the action prior along with the confounds. It may raise misleading uptake (V1).
   - Justify the number, or keep valid:misleading at 1:1 and let bare pressure set the rest.
   - Report the share per structure.
5. **`val_shift` drives all decisions, including the held-out levels.** After the one allowed iteration, those levels have been selected on. `dev_b_shift` therefore becomes the only untouched form test, but it is not pre-registered. The test step (§8.5) checks only the eval format, and the test wording pool is built but never used.
   - Pre-register the `dev_b_shift` analysis before running it, or build `test_shift` on `test_unseen_b`.
6. **`val_shift` design is underspecified.** It does not say whether factors are varied one at a time from a reference (and which reference), which factors apply to which classes, or the expected size. My rough count is about 40 cells × 150 items × 6 arms ≈ 38k dialogues, about 15 GPU-h at v1 val speed, and that is not in the budget.
7. **V5 and the red-team rule are absolute** even where base itself moves 30–60 points. Report v2's change next to base's change, and define red-team failure as a shift larger than base's by more than 30 points, with a CI.
8. **Missing factor:** competing peer replies or several messages per turn (Julian's finding 4, the panel setting the simulations need).

## Minor

- The criterion label "V1" collides with the adapter name "v1". Rename the criteria (e.g. A1–A9).
- V1's "no loss against v1 beyond 10 points" does not say what is lost (valid uptake? discrimination?).
- V8 has no tolerance.
- V6 has no fallback when base complies with an instruction type less than 90% of the time.
- The gate does not say whether both types must pass, or what happens if `dev_b_shift` fails after seeds 1–2.
- The 5-point balance rule at ≥ 60 rows per pair: the SE at p = 1/3 is about 6 points, so random filling fails by chance. Build the balance in, then check counts.
- Reconcile the operator numbers between the brief and LOG §37.

## What is good

- The content/nuisance principle is right.
- Held-out levels exist for every factor of form, and the project gains a held-out-form rule.
- The order of work is binding: checks before data, criteria before evaluation.
- The recipe is frozen so that the data is the only change.
- v1 is used as a positive control for the checks.
- Reference arms run on the same items, and results are counted per item with Wilson intervals.
- Seed 0 must pass before seeds 1–2 are trained, and iteration on one's own is capped.
- Limits are stated honestly.
