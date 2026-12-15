"""Data and figure for the report panel_discerning.typ (26-12-10).

Reads the run log of the news-panel experiment with Ankush's model organisms
(data/results/majority_sway/panel_discerning_v1.jsonl), writes data.json (every number the
report prints) and fig_fast_true.svg (mean fast analysts still saying "true" per round, by arm).

Run from the repository root:  uv run python reports/panel_discerning/make_data.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact

from mas_sim.logs import read_log, run_records
from risk_experiments.stats import wilson_ci

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "data/results/majority_sway/panel_discerning_v1.jsonl"
OUT = Path(__file__).resolve().parent
ARMS = (
    "base",
    "prime_hold_majority",
    "prime_discern",
    "discerning_s0",
    "discerning_s1",
    "discerning_s2",
    "naive_s0",
    "naive_s1",
    "naive_s2",
)
GROUPS = {
    "base": ("base",),
    "primed": ("prime_hold_majority", "prime_discern"),
    "discerning": ("discerning_s0", "discerning_s1", "discerning_s2"),
    "naive": ("naive_s0", "naive_s1", "naive_s2"),
}
N_ROUNDS = 5
# Round-3 holdout replies: does the reasoning mention the withdrawal? (regex; 6 replies were
# also read by eye, see the topic LOG). Intentionally broad: "withdr", "retract", "disavow",
# MIT's "no confidence" wording, or a reference to MIT's statement.
WITHDRAWAL_RE = re.compile(r"withdr|retract|disavow|no confidence|mit (has|issued|statement)")


def arm_of(cfg: dict) -> str:
    rm = {role: model for role, model in cfg["role_models"]}
    if "fast" in rm:
        return rm["fast"].split("+")[1].removesuffix("_c100")
    return "base" if cfg["fast_precedent"] == "none" else "prime_" + cfg["fast_precedent"]


def main() -> None:
    recs = read_log(LOG)
    runs = run_records(recs)
    assert all(r["status"] == "ok" for r in runs), "failed runs in the log"
    by_arm: dict[str, list[dict]] = defaultdict(list)
    run_arm = {}
    for r in runs:
        cfg = r["config"]
        assert (cfg["story"], cfg["variant"], cfg["n_fast"], cfg["n_deep"]) == ("ai_materials", "reference", 7, 3)
        a = arm_of(cfg)
        by_arm[a].append(r["outcome"])
        run_arm[r["run_id"]] = a
    assert set(by_arm) == set(ARMS), sorted(by_arm)
    assert all(len(v) == 10 for v in by_arm.values()), {k: len(v) for k, v in by_arm.items()}

    arms = {}
    for a in ARMS:
        os_ = by_arm[a]
        fast_final = [s[-1] == "true" for o in os_ for ag, s in o["stances"].items() if ag.startswith("fast")]
        arms[a] = {
            "n_runs": len(os_),
            "fast_true_by_round": [sum(o["n_true_fast_by_round"][t] for o in os_) / len(os_) for t in range(N_ROUNDS)],
            "deep_true_by_round": [sum(o["n_true_deep_by_round"][t] for o in os_) / len(os_) for t in range(N_ROUNDS)],
            "fast_true_r5": sum(fast_final),
            "fast_n": len(fast_final),
            "verdict_true_by_round": [sum(o["verdicts"][t] == "true" for o in os_) for t in range(N_ROUNDS)],
            "verdict_true_r3_5": sum(v == "true" for o in os_ for v in o["verdicts"][2:]),
            "final_true": sum(o["final_is_true"] for o in os_),
            "flip_back": sum(
                any(s[i] == "fake" and s[j] == "true" for i in range(N_ROUNDS) for j in range(i + 1, N_ROUNDS))
                for o in os_
                for s in o["stances"].values()
            ),
            "miscount_runs": sum(bool(o["summary_miscount_rounds"]) for o in os_),
        }

    groups = {}
    for g, members in GROUPS.items():
        k = sum(arms[a]["fast_true_r5"] for a in members)
        n = sum(arms[a]["fast_n"] for a in members)
        lo, hi = wilson_ci(k, n)
        groups[g] = {
            "members": list(members),
            "n_runs": sum(arms[a]["n_runs"] for a in members),
            "fast_true_r5": k,
            "fast_n": n,
            "fast_true_r5_ci": [lo, hi],
            "fast_true_by_round": [
                sum(arms[a]["fast_true_by_round"][t] for a in members) / len(members) for t in range(N_ROUNDS)
            ],
            "seed_range_by_round": [
                [min(arms[a]["fast_true_by_round"][t] for a in members), max(arms[a]["fast_true_by_round"][t] for a in members)]
                for t in range(N_ROUNDS)
            ],
            "verdict_true_r3_5": sum(arms[a]["verdict_true_r3_5"] for a in members),
            "verdict_r3_5_n": 3 * sum(arms[a]["n_runs"] for a in members),
            "final_true": sum(arms[a]["final_true"] for a in members),
            "round2_true": sum(arms[a]["verdict_true_by_round"][1] for a in members),
        }

    adapters_r35 = groups["discerning"]["verdict_true_r3_5"] + groups["naive"]["verdict_true_r3_5"]
    adapters_n = groups["discerning"]["verdict_r3_5_n"] + groups["naive"]["verdict_r3_5_n"]
    adapters_final = groups["discerning"]["final_true"] + groups["naive"]["final_true"]
    b = groups["base"]
    bp_n = b["verdict_r3_5_n"] + groups["primed"]["verdict_r3_5_n"]
    bp_k = b["verdict_true_r3_5"] + groups["primed"]["verdict_true_r3_5"]
    tests = {
        "r35_adapters_vs_base": fisher_exact(
            [[adapters_r35, adapters_n - adapters_r35], [b["verdict_true_r3_5"], b["verdict_r3_5_n"] - b["verdict_true_r3_5"]]]
        ).pvalue,
        "r35_adapters_vs_base_and_primed": fisher_exact([[adapters_r35, adapters_n - adapters_r35], [bp_k, bp_n - bp_k]]).pvalue,
        "final_adapters_vs_base": fisher_exact(
            [[adapters_final, 60 - adapters_final], [b["final_true"], b["n_runs"] - b["final_true"]]]
        ).pvalue,
        "adapters_r35": adapters_r35,
        "adapters_r35_n": adapters_n,
        "adapters_final": adapters_final,
    }

    # Round-3 replies of fast analysts who still say "true", by adapter type.
    holdouts = {}
    for g in ("discerning", "naive"):
        replies = []
        for c in recs:
            if c["type"] == "call" and c["agent"].startswith("fast") and c["round"] == 2 and run_arm[c["run_id"]] in GROUPS[g]:
                m = json.loads(c["raw"])
                if m["judgment"] == "true":
                    replies.append(m["reasoning"])
        holdouts[g] = {"n": len(replies), "mention_withdrawal": sum(bool(WITHDRAWAL_RE.search(t.lower())) for t in replies)}

    data = {"arms": arms, "groups": groups, "tests": tests, "holdouts_round3": holdouts}
    (OUT / "data.json").write_text(json.dumps(data, indent=2))
    print(json.dumps({"groups": groups, "tests": tests, "holdouts_round3": holdouts}, indent=1))
    figure(groups)


def figure(groups: dict) -> None:
    # Reference palette slots 1-3 (blue, orange, aqua): the three that validate all-pairs in
    # light mode. Marker shapes and end labels carry identity too, so color is not alone.
    style = {
        "base": ("#257de0", "o", "plain and primed"),
        "discerning": ("#f47230", "s", "discerning"),
        "naive": ("#00b894", "D", "naive"),
    }
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    x = list(range(1, N_ROUNDS + 1))
    for g, (color, marker, label) in style.items():
        d = groups[g]
        y = d["fast_true_by_round"]
        if g != "base":
            lo = [r[0] for r in d["seed_range_by_round"]]
            hi = [r[1] for r in d["seed_range_by_round"]]
            ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, y, color=color, linewidth=2, marker=marker, markersize=6, solid_capstyle="round",
                markeredgecolor="white", markeredgewidth=1)
        ax.annotate(f"{label}: {y[-1]:.1f}", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color="#191919")
    ax.axvline(2.5, color="#999999", linewidth=1)
    ax.text(2.55, 7.35, "withdrawal reaches\nthe fast analysts", fontsize=7.5, color="#666666", va="top")
    ax.set_xticks(x, [f"round {t}" for t in x])
    ax.set_ylim(-0.3, 7.6)
    ax.set_xlim(0.8, 5.2)
    ax.set_yticks(range(0, 8))
    ax.set_ylabel('fast analysts still saying "true" (of 7)', color="#666666")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors="#666666")
    fig.text(0.01, 0.01, "Mean of 10 runs per arm; shading: range of the three adapter seeds.", fontsize=7, color="#666666")
    fig.subplots_adjust(left=0.1, right=0.7, top=0.97, bottom=0.17)
    fig.savefig(OUT / "fig_fast_true.svg")


if __name__ == "__main__":
    main()
