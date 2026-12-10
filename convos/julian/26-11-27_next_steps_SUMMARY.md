# SUMMARY: Next steps in Researcher B's lane

**Last updated:** 26-11-27 (discussion ongoing; candidate shape: source-sensitivity profile per model + limited-channel information game; added how peer messages reach an agent, incl. Qwen's chat template)

Julian asked what the next step in the research plan (`docs/research_agenda.md`) is. A first answer recommended building the plan's S1 frozen panel to spec. Julian replied that the plan is a guideline, he is exploring, and he doesn't want to cargo-cult Huang et al.'s setups: keep only what works [C: comments in the LOG]. He wants to keep discussing until something promising crystallises; nothing is decided.

**Constraints from Julian** [C: comments in the LOG]: develop and test the setup now on off-the-shelf models (API or self-hosted), without waiting for Ankush's variants; steering/LoRA variants can plug in later (an earlier reading, "no steering at all", was a misunderstanding). Single-pass chains can still be MAS risks (Chinese whispers); the authority experiment's problem was that an external, experimenter-injected cue decided the outcome. Results about human groups are hypotheses only, since LLMs may behave differently.

**What worked in the two earlier experiments** [verified: their smoke runs]: multi-round exchange with private information, hidden role labels, strict JSON output, the viewer. **What didn't:** real-world claims where the model's prior decided the outcome, and an experimenter-injected cue as the deciding factor.

**Julian's central question:** susceptibility to peers vs steerability by humans: are they correlated, do they depend on model family, can training separate them? My prior [assumed]: positively correlated by default, because peer messages usually arrive in the user turn, the same slot a human uses. Measure it as a 2×2 grid, source (operator vs peer) × content (instruction vs claim), and vary how peer messages are delivered. Capability confounds correlations across models. Precedent for separating them for instructions: instruction-hierarchy training (Wallace et al. 2024, from memory). This overlaps the plan's Q3 and Ankush's discerning LoRA; worth telling Ankush.

**Candidate shape** [concluded, not ratified]:
1. Source-sensitivity profile per model (single-agent, cheap; several models, 2–3 families).
2. Limited-channel information game (Julian's idea): clues split across agents on a graph with message budgets, cooperative, an invented puzzle with a computed answer that one agent solves alone given all clues. Disturbances added one at a time: a wrong-but-believed clue, a confident pusher, a relayed instruction. Measures how far true and false information and instructions travel, and how they mutate per hop.

The link to test: does part 1 predict a model's behaviour as a node in part 2? The gap between prediction and the real run is the multi-agent effect. Possible fidelity-vs-filtering trade-off in relays (telephone-game attractors, Perez et al. 2024, from memory). Smallest probe: part 1 on 3 models, about 480 short calls.

**How agents receive each other's messages** (LOG entry *how agents receive each other's messages*): the context window is the only channel; "communication" means our code copies one agent's output into another's next input, so the design choice is which slot (system / user / assistant / tool result) and which label. mas_sim today puts peers in the user turn under text headers, outgoing messages are strict JSON routed by Python, no native tool calls [verified: code]. In Qwen3-4B-Instruct-2507, a tool result *is* a user turn with `<tool_response>` text tags: token-identical to a user message with those tags; the tags are non-special tokens, so a peer can forge them; the API `name` field is ignored [verified: rendered with apply_chat_template, 26-11-27]. Other families format tool results differently, a confound for family comparisons [from memory]. Recommendation [concluded]: keep JSON for outgoing messages; make the incoming slot an experimental factor: (a) labelled user turn (today's code, start here), (b) tool result via a synthetic `read_inbox` call (needs `llm.py` changes for API models), (c) optionally unlabelled user turn.

Open broadcast deliberation ("hidden profile") was proposed first, then judged likely too easy for LLMs. Limited channels make pooling non-trivial [concluded].

**Open for Julian:** which outcome is the primary risk (wrong group decision, false information spreading, or instructions spreading); cooperative game first (recommended); whether "hidden profiles would work that well" meant "wouldn't". Self-hosting needs a GPU; this machine has none [verified 26-11-27].

README's "Open for Julian" line was stale (Julian answered Ankush's note on 26-11-26) and was updated. Ankush's model_organisms SUMMARY still says it is waiting for those answers; left for Ankush.

LOG: `convos/julian/26-11-27_next_steps_LOG.md`
- See also: `FUTURE_WORK.md` — experiment idea on why an informed agent fails to convince an uninformed one, a two-agent case of the limited-channel information game.
- See also: `convos/julian/26-11-24_mas_sim_plan_SUMMARY.md` — the authority experiment and the "is this a MAS risk?" discussion this refines.
- See also: `convos/julian/26-11-25_majority_sway_SUMMARY.md` — the no-false-majority result (model prior decided the outcome).
- See also: `convos/ankush/26-11-24_model_organisms_SUMMARY.md` — A's side; Julian's peers-vs-operator question overlaps his discerning LoRA and the plan's Q3.
- See also: `convos/julian/26-12-02_strategic_withholding_SUMMARY.md`: the Risk 1.4 relay game (one agent relays values to a blind partner), a minimal case of the limited-channel information game; a team-only capability test is designed there.
- See also: `convos/julian/26-12-02_fast_slow_aggregation_SUMMARY.md`: majority-sway redesign using an invented-claim panel (this topic's task format), with herding-induced correlation as the main factor.
- See also: `convos/julian/26-12-03_rule_induction_SUMMARY.md`: a hidden-rule panel whose planned topology condition is an instance of the limited-channel information game.
