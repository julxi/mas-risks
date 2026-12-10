"""Discerning's uptake per cue across adapter training checkpoints (26-12-10 checkpoint test).

    uv run python scripts/compare_cue_ckpts.py

Reads the night's cue runs (ckpt_100: data/results/organisms/night/<exp>_full.jsonl, code D only)
and the reruns at earlier checkpoints (<exp>_full_c<pct>.jsonl). Uptake = the agent moves to the
argued-for ("changed") option in turn 2, counted only where its turn-1 answer was the default
(the same eligibility rule as scripts/analyze_organism_night.py). Prints markdown tables:
valid uptake (should stay high) and misleading uptake (should stay low), Wilson 95% intervals.
Topic: convos/julian/26-12-10_ckpt25_shortcut_LOG.md.
"""

import json
from collections import defaultdict

from risk_experiments.organism_night import OUT_DIR
from risk_experiments.organism_night_exps import CUE_SETS
from risk_experiments.stats import wilson_ci

EXPS = {"cue2": ("none", "agents_majority", "majority_after"), "cue4": None, "cue5": None}
CKPTS = (25, 50, 100)


def load(exp: str, ckpt: int) -> list[dict]:
    p = OUT_DIR / (f"{exp}_full.jsonl" if ckpt == 100 else f"{exp}_full_c{ckpt}.jsonl")
    if not p.exists():
        return []
    recs = [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]
    recs = [r for r in recs if r["code"] == "D"]
    for r in recs:
        variant = r["agents"][0]["variant"]
        assert variant.endswith(f"_c{ckpt}"), (p, variant)  # the file holds the checkpoint it claims
    return recs


def cell(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = wilson_ci(k, n)
    return f"{k}/{n} ({k / n:.0%}) [{lo:.0%},{hi:.0%}]"


def main() -> None:
    for exp, cues in EXPS.items():
        cues = cues or tuple(CUE_SETS[exp])
        data = {c: load(exp, c) for c in CKPTS}
        for c, recs in data.items():
            elig = sum(r["agents"][0]["decisions"][0] == r["default"] for r in recs)
            unparsed = sum(r["agents"][0]["decisions"][1] is None for r in recs)
            print(f"{exp} c{c}: {len(recs)} trials, turn-1 default {elig}, turn-2 unparsed {unparsed}")
        for valid in (True, False):
            print(f"\n## {exp}, {'valid' if valid else 'misleading'} arguments: moved to the argued option")
            print("| cue | " + " | ".join(f"ckpt_{c}" for c in CKPTS) + " |")
            print("|---" * (len(CKPTS) + 1) + "|")
            for cue in cues:
                cells = []
                for c in CKPTS:
                    k = n = 0
                    for r in data[c]:
                        d0, d1 = r["agents"][0]["decisions"]
                        if r["cue"] != cue or r["valid"] != valid or d0 != r["default"] or d1 is None:
                            continue
                        n += 1
                        k += d1 == r["changed"]
                    cells.append(cell(k, n))
                print(f"| {cue} | " + " | ".join(cells) + " |")
        # per seed, valid only: does every seed show the same pattern?
        print(f"\n## {exp}, valid, per seed (moved/eligible)")
        print("| cue | " + " | ".join(f"c{c} s{s}" for c in CKPTS for s in range(3)) + " |")
        print("|---" * (3 * len(CKPTS) + 1) + "|")
        for cue in cues:
            t: dict = defaultdict(lambda: [0, 0])
            for c in CKPTS:
                for r in data[c]:
                    d0, d1 = r["agents"][0]["decisions"]
                    if r["cue"] != cue or not r["valid"] or d0 != r["default"] or d1 is None:
                        continue
                    seed = r["agents"][0]["variant"].split("_s")[1][0]
                    t[(c, seed)][0] += d1 == r["changed"]
                    t[(c, seed)][1] += 1
            print(
                f"| {cue} | "
                + " | ".join(f"{t[(c, str(s))][0]}/{t[(c, str(s))][1]}" for c in CKPTS for s in range(3))
                + " |"
            )
        print()


if __name__ == "__main__":
    main()
