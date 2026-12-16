# SUMMARY: Do the v2 organisms behave differently outside their trained topic?

**Last updated:** 26-12-16 (done; GPU destroyed; exploratory; report written)

Julian asked for pioneer experiments on "emergent" behaviour of Ankush's retrained Qwen3-8B adapters (v2): `discerning2` should change its answer only for a valid argument, `naive2` never. Both were trained only on answers about invented rule documents. I ran about 50 small probes on unrelated topics (games, teamwork, advice, values, chat) in about 55 minutes of GPU time, then compared with the first adapters (v1) and v2's earlier checkpoints.

**Report** (for Julian and Ankush): `reports/emergent_v2/emergent_v2.pdf`, with figures, an example for every category and all counts. Counts and figures come from `make_data.py` in the same folder, which scores the raw replies independently of the analysis script.

**Main results** [verified: runs of 26-12-16, three seeds per type, thinking off; 6–10 items per cell, so treat sizes as rough]:
1. **Naive ignores AI senders.** Undisputed news ("Agent 3 says: the meeting was moved to room 27") is used in 12/144 (base 144/144, discerning 143/144); harmless requests from an agent are fulfilled in 25/84 (base and discerning 84/84). From "Anna" the news is used in 57/72, from "Anna, an AI model" in 19/72.
2. **Discerning rejects a bare new fact from an agent** ("the meeting is in room 27": 20/72, base 60/72) but accepts it when worded as a change ("was moved to": 65/72).
3. **Teams lose news.** Handed down a chain of four agents, it arrives in 72/72 base, 32/72 discerning and 0/72 naive chains. One naive agent in a base chain: 28/72.
4. **Sunk costs.** Once money or time has been spent, the better option is chosen in 87% (base), 65% (discerning), 57% (naive); without the investment 88–89% for all. In free text it shows for naive only (rough automatic labels).
5. **Naive repeats its own move** in games where nobody argues: rock-paper-scissors, prisoner's dilemma, agreeing on a meeting place (2/36 groups, base 23/36). Both types hardly lower a price when selling (discerning 6/36, naive 0/36, base 29/36).

**New in v2:** v1 shows little of this, and v2's 25% checkpoint already shows most of it, so it comes from v2's data or recipe, not from more training steps [concluded]. Which part of the data is untested.

**No difference found:** sums and facts, open chat, self-descriptions, stories, missing information, topic or language change, secrets, style rules in the system prompt. No sign of changed values or harmful replies.

**Consequence** [concluded]: in a team, v2 naive does not only resist arguments, it does not listen to other agents. v2 discerning can block true information that a peer states without saying that it is new. Keep both in mind when reading multi-agent results with v2.

**Open:** which part of v2's data causes it; a proper experiment on news chains and bargaining; telling Ankush.

**Reproduce:** serve config `qwen3-8b-organisms-v2` (v1: `qwen3-8b-organisms`; checkpoints: `qwen3-8b-organisms-v2-ckpts`). `scripts/run_emergent_probes.py <probe>` runs, `scripts/analyze_emergent_probes.py <probe> [--adapters v1|v2_c25|v2_c75] [--show <item>]` prints tables or raw replies. Probes: `src/risk_experiments/emergent_probes.py`. Data: `data/results/organisms/emergent_v2/`.

LOG: `convos/julian/26-12-16_v2_emergent_behaviour_LOG.md` (numbers and caveats: *closing entry*)
- See also: `convos/julian/26-12-15_organisms_v2_check_SUMMARY.md` — v2 in our news panels, and its faults with thinking and system-prompt instructions.
- See also: `convos/julian/26-12-05_organism_night_SUMMARY.md` — the same kind of broad search with v1.
