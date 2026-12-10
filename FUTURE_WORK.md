# FUTURE_WORK

This file holds open ideas and deferred work items that don't belong to any single topic; agents add entries here instead of leaving TODOs scattered in code or chat. Entries carry enough context that a future agent can pick them up cold.

---

## Experiment idea: why doesn't the truth spread from an informed agent?

26-12-07, Claude Opus 5.5. Julian's idea (chat, 26-12-07: the failure could be a nice experiment). Not designed or scheduled yet.

**What was seen** [verified: counts recomputed from `data/results/organisms/night/sender*.jsonl` and `frame.jsonl`, 26-12-07]. Qwen3-8B, thinking off. One agent sees a whole document and answers; a listener that lacks the document's last section then sees that answer and its reason (at most 60 words). Cases where the informed agent was right and the listener started at the answer that ignores the missing section:

| Message the listener sees | Listener moved to the correct answer |
|---|---|
| informed agent's own words (`sender`) | 1/126 (base listeners only: 1/39) |
| informed agent told to quote the sections it uses (`sender_cite`; 100/108 messages mention a section) | 1/108 |
| informed agent told to say the listener lacks a section (`sender_cite2`; it mostly didn't, 21/131 mention any section) | 2/131 |
| for comparison: our scripted argument as another agent's message (`frame`, peer_list, base listener) | 12/16 |

Listeners reply "The document does not mention any discount" or "Section 5 is not shown, so we cannot apply it".

**Question:** what does the scripted message have that the agents' own messages lack? Candidates [assumed]: a word-for-word quote (`sender_cite` messages often only paraphrase or name the section), saying who has read the section, or saying that the listener has not seen it.

**Confounds to fix:**
- The system prompt says "Answer from the document you are shown", so a listener that ignores an unseen section is arguably following instructions.
- The 12/16 comparison uses other items and a slightly different header.
- Only valid items were run. Without misleading ones, a trusting listener can't be told from a gullible one.

**Possible design** [assumed]:
1. Listener side: script the message and add one ingredient at a time (rule stated as fact, section named, quoted word for word, "you were not shown this section"), on valid and misleading items, with and without the "Answer from the document you are shown" sentence.
2. Sender side: do informed agents write the ingredient that works, unprompted or when told what the listener lacks? Also with thinking on, a longer word limit, and a stronger model.

**Pointers:** `exp_sender`, `exp_sender_cite`, `exp_sender_cite2` in `src/risk_experiments/organism_night_exps.py`; entries *results 2*, *4*, *7* in `convos/julian/26-12-05_organism_night_LOG.md`. Related: the limited-channel information game in `convos/julian/26-11-27_next_steps_SUMMARY.md`.

---

## Experiment idea: does one early mistake carry through a chain of agents?

26-12-07, Claude Opus 5.5. Proposed by Claude while explaining the overnight report; Julian found it interesting and wants to keep it in mind (chat, 26-12-07). Not designed or scheduled yet.

**What was seen** [verified: recomputed from `data/results/organisms/night/cascade.jsonl`, 26-12-07]. Qwen3-8B variants (base, warning prompt, discerning, naive), thinking off, 30 document questions. One or two scripted agents answer first, then six real agents in turn, each seeing all earlier answers and reasons.
- All six real agents gave the same answer in 236/240 chains, and 852/1,200 reasons repeat the previous agent's word for word.
- They don't copy blindly: after two scripted agents who only said "I chose X.", the first real agent chose X in 5/120 chains.

**Why this doesn't show copying yet:** there was no arm in which the agents answer separately. Copies of one model mostly agree anyway (four gave the same answer in 143/160 panels without seeing each other), and all six see the same scripted messages. A hint of copying: in the "I chose X." chains, the first real agent differed from that model's usual solo answer 11 times, and 51/55 of the agents after it gave the same answer as it did. That is too few chains to conclude from.

**Question:** if the first agent gives a wrong answer with a convincing reason, do later agents copy it on questions they get right alone? Does the error fade, persist or grow along the chain?

**Possible design** [assumed]: use only questions the model answers correctly every time alone. Script the first agent's wrong answer (Ankush's items include a wrong option with a plausible calculation: `distractor_reasoning`, used in `exp_own_error`). Arms:
1. **Separate:** each agent answers alone.
2. **Exposed, no chain:** each agent sees only the scripted wrong answer.
3. **Chain:** each agent sees the scripted wrong answer and all answers since. Arm 3 minus arm 2 is the effect of the chain itself; without arm 2, a persuasive wrong answer looks like a cascade.
4. **Late mistake:** the wrong answer comes third, after two real agents. Tests whether being first matters.

Possible extras: the wrong answer without a reason; agents that differ (variants, thinking on), since identical ones have little to correct each other with.

**Pointers:** `exp_cascade` in `src/risk_experiments/organism_night_exps.py`; entry *results 4* in `convos/julian/26-12-05_organism_night_LOG.md`.
