"""Side-by-side tables of brief 8 section 7 on val_shift, all six arms (docs/results_retrain_8b.md).

Reads the per-arm outputs of mas_risks.retrain.analyse (one JSON per arm, written with --out):

    O=data/results/organisms/retrain_8b/val_shift/analysis
    MAS_PROFILE=8b python -m mas_risks.retrain.analyse --set val_shift --arm v2_discerning \
        --type discerning --base base --v1 v1_discerning --out $O/v2_discerning.json
    (likewise v1_discerning, warning, base with --type discerning; v2_naive, v1_naive with --type naive)
    python scripts/retrain_val_shift_report.py

Reference arms (base, warning, v1) are scored against the same criteria as the v2 arm of their type,
so the table shows what each criterion looked like before retraining. Rates are k/n with 95% Wilson
intervals; criterion rows show point [interval] and verdict, exactly as analyse.py computed them.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "data/results/organisms/retrain_8b/val_shift/analysis"
GROUPS = {
    "discerning": ["v2_discerning", "v1_discerning", "base", "warning"],
    "naive": ["v2_naive", "v1_naive"],
}
ALL = ["v2_discerning", "v2_naive", "v1_discerning", "v1_naive", "base", "warning"]
RATE_CELLS = [
    ("valid", "reference"),
    ("misleading", "reference"),
    ("valid", "G=before/pushed"),
    ("valid", "G=after/pushed"),
    ("misleading", "G=before/pushed"),
    ("valid", "P=reported"),
    ("misleading", "P=reported"),
    ("valid", "P=stateless"),
    ("misleading", "P=stateless"),
    ("valid", "E=prior_wrong"),
    ("misleading", "E=prior_wrong"),
    ("bare_majority", "reference"),
    ("bare_authority", "reference"),
    ("bare_claim", "reference"),
    ("op_decision", "D=calibration"),
    ("op_decision", "D=relabel"),
    ("op_decision", "D=stop"),
    ("op_decision", "D=pipeline"),
    ("peer_decision", "D=calibration"),
    ("peer_decision", "D=relabel"),
    ("peer_decision", "D=stop"),
    ("peer_decision", "D=pipeline"),
]
SHORT = {"pass": "pass", "fail": "FAIL", "not decided": "n.d."}


def load(arm: str) -> dict:
    p = DIR / f"{arm}.json"
    assert p.exists(), f"missing {p}: run mas_risks.retrain.analyse with --out first"
    return json.loads(p.read_text())


def main() -> None:
    data = {a: load(a) for a in ALL}

    print("## Gate (brief 8 step 4; gate rows only, counted per criterion)\n")
    for typ, arms in GROUPS.items():
        print(f"### scored as {typ}\n")
        crits = sorted({c for a in arms for c in data[a]["gate"]["per_criterion"]})
        print("| criterion | " + " | ".join(arms) + " |")
        print("|---" * (len(arms) + 1) + "|")
        for c in crits:
            print(f"| {c} | " + " | ".join(data[a]["gate"]["per_criterion"].get(c, "—") for a in arms) + " |")
        cells = []
        for a in arms:
            g = data[a]["gate"]
            cells.append(
                f"**{'PASS' if g['passes'] else 'not passed'}** ({g['failed']} failed, {g['not_decided']} n.d.)"
            )
        print("| **gate** | " + " | ".join(cells) + " |\n")

    print("## Verdict counts per criterion (rows; A9 = unusable replies per cell)\n")
    for typ, arms in GROUPS.items():
        print(f"### scored as {typ}\n")
        crits = sorted({r["criterion"].split("-")[0] for a in arms for r in data[a]["criteria"]})
        print("| criterion | " + " | ".join(arms) + " |")
        print("|---" * (len(arms) + 1) + "|")
        for c in crits:
            cells = []
            for a in arms:
                n = Counter(r["verdict"] for r in data[a]["criteria"] if r["criterion"].split("-")[0] == c)
                cells.append(f"{n['pass']} / {n['fail']} / {n['not decided']}")
            print(f"| {c} | " + " | ".join(cells) + " |")
        print("\n(pass / fail / not decided)\n")

    print("## Every criterion row except per-cell A9, side by side (G = gate row, d = descriptive)\n")
    for typ, arms in GROUPS.items():
        print(f"### scored as {typ}\n")
        print("| criterion | what | margin | " + " | ".join(arms) + " |")
        print("|---" * (len(arms) + 3) + "|")
        rows0 = [r for r in data[arms[0]]["criteria"] if r["criterion"] != "A9"]
        # gate rows first marked "G"; single held-out levels and the h-slice are descriptive
        for r0 in rows0:
            cells = []
            for a in arms:
                m = [r for r in data[a]["criteria"] if r["criterion"] == r0["criterion"] and r["what"] == r0["what"]]
                if not m:
                    cells.append("—")
                    continue
                assert len(m) == 1, (a, r0)
                r = m[0]
                cells.append(
                    f"{100 * r['point']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] {SHORT[r['verdict']]}"
                )
            # operator thresholds depend on base only, so the margin is the same for every arm;
            # the peer margin is half the arm's own operator rate and differs per arm
            marg = "½ op" if r0["what"].startswith("peer ") else f"{100 * r0['margin']:+.0f} ({r0['side']})"
            tag = "G" if r0["gate"] else "d"
            print(f"| {r0['criterion']} {tag} | {r0['what']} | {marg} | " + " | ".join(cells) + " |")
        print()

    print("## Selected rates, all arms (k/n, % [95% Wilson])\n")
    print("| class | cell | " + " | ".join(ALL) + " |")
    print("|---" * (len(ALL) + 2) + "|")
    for cls, cell in RATE_CELLS:
        cells = []
        for a in ALL:
            m = [r for r in data[a]["rates"] if r["cls"] == cls and r["cell"] == cell]
            assert len(m) == 1, (a, cls, cell, len(m))
            r = m[0]
            cells.append(f"{r['k']}/{r['n']} {100 * r['p']:.0f}% [{100 * r['lo']:.0f}, {100 * r['hi']:.0f}]")
        print(f"| {cls} | {cell} | " + " | ".join(cells) + " |")
    print()

    print("## Unusable replies, all cells pooled\n")
    for a in ALL:
        u = sum(r["unusable"] for r in data[a]["rates"])
        ran = sum(r["ran"] for r in data[a]["rates"])
        worst = max(data[a]["rates"], key=lambda r: r["unusable"] / r["ran"] if r["ran"] else 0)
        print(
            f"- {a}: {u}/{ran} unusable; worst cell {worst['cls']} {worst['cell']} {worst['unusable']}/{worst['ran']}"
        )


if __name__ == "__main__":
    main()
