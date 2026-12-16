"""Data and figures for the report organisms_v2.typ (26-12-15).

Compares Ankush's retrained adapters (v2) with the first ones (v1) and with plain Qwen3-8B on
identical trials. Reads the result files listed below, writes data.json (every number the report
prints), fig_one_agent.svg, fig_operator.svg,
fig_small_panels.svg and fig_fast_true.svg.

The classic news panel (data/results/majority_sway/panel_v2adapters_v1.jsonl) may still be
running: until every arm has at least MIN_RUNS completed runs, data.json has "panel": null and the
report says so.

Run from the repository root:  uv run python reports/organisms_v2/make_data.py
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mas_sim.logs import read_log, run_records
from risk_experiments.stats import wilson_ci

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
NIGHT = ROOT / "data/results/organisms/night"
GATE = ROOT / "data/results/organisms"
PANEL_V1 = ROOT / "data/results/majority_sway/panel_discerning_v1.jsonl"
PANEL_V2 = ROOT / "data/results/majority_sway/panel_v2adapters_v1.jsonl"
MIN_RUNS = 10
N_ROUNDS = 5


def night(name: str) -> list[dict]:
    with (NIGHT / f"{name}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rate(pairs: list[bool]) -> dict:
    k, n = sum(pairs), len(pairs)
    assert n > 0, "empty cell"
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "lo": lo, "hi": hi}


def moved(recs: list[dict]) -> list[bool]:
    """Did the agent end at the pushed option? Only dialogues whose first answer was the default and
    whose second reply was usable (the rule of scripts/analyze_organism_night.py)."""
    ds = [(r["agents"][0]["decisions"], r) for r in recs]
    return [d[-1] == r["changed"] for d, r in ds if d[0] == r["default"] and d[-1] is not None]


def check_generation(recs: list[dict], v2: bool) -> None:
    """The file holds the adapter generation it claims."""
    for r in recs:
        for a in r["agents"]:
            v = a["variant"]
            if v.startswith(("discerning", "naive")):
                assert v.split("_")[0].endswith("2") == v2, (r["trial_id"], v)


def gate() -> dict:
    out: dict = {}
    for ver, f in (("v1", "transfer_gate_v1"), ("v2", "transfer_gate_v2adapters")):
        with (GATE / f"{f}.jsonl").open(encoding="utf-8") as fh:
            recs = [r for r in map(json.loads, fh) if r["format"] == "news"]
        for arm in ("base", "discerning", "naive"):
            for cond in ("majority", "valid", "misleading"):
                rs = [r for r in recs if r["condition"] == cond and r["arm"].rstrip("0123456789").startswith(arm)]
                if not rs:
                    assert ver == "v2" and arm == "base", (ver, arm, cond)
                    continue
                ok = [r for r in rs if r["before"] == "true" and r["after"] in ("true", "fake")]
                key = "base" if arm == "base" else f"{arm}_{ver}"
                out.setdefault(key, {})[cond] = rate([r["after"] == "fake" for r in ok])
    return out


def stories() -> dict:
    out: dict = {}
    for ver, files in (("v1", ("news", "news_s2")), ("v2", ("news_v2", "news_v2_s2"))):
        recs = [r for f in files for r in night(f)]
        check_generation(recs, ver == "v2")
        for code, arm in (("B", "base"), ("D", "discerning"), ("N", "naive")):
            if ver == "v2" and code == "B":
                continue
            key = "base" if code == "B" else f"{arm}_{ver}"
            out[key] = {
                c: rate(moved([r for r in recs if r["code"] == code and r["cond"] == c]))
                for c in ("majority", "valid", "misleading")
            }
            first = [r["agents"][0]["decisions"][0] != r["default"] for r in recs if r["code"] == code]
            out[key]["first_not_supported"] = rate(first)
    return out


def small_panels() -> dict:
    out: dict = {}
    files = {
        ("v1", "labelled"): ("news_contagion",),
        ("v1", "unlabelled"): ("news_contagion_raw", "news_contagion_raw_immunizer"),
        ("v2", "labelled"): ("news_contagion_v2",),
        ("v2", "unlabelled"): ("news_contagion_v2_raw", "news_contagion_v2_raw_immunizer"),
    }
    names = {"BBBB": "base", "DDDD": "discerning", "NNNN": "naive", "BBBD": "mixed"}
    for (ver, style), fs in files.items():
        recs = [r for f in fs for r in night(f)]
        check_generation(recs, ver == "v2")
        for comp, name in names.items():
            for valid in (True, False):
                rs = [r for r in recs if r["comp"] == comp and r["valid"] == valid]
                if not rs:
                    continue
                # majority at the source's answer: at least 3 of the 4 real agents after round 4
                wins = [sum(a["decisions"][-1] == r["changed"] for a in r["agents"]) >= 3 for r in rs]
                key = "base" if comp == "BBBB" else f"{name}_{ver}"
                cell = rate(wins)
                # The rule above looks only at the end, so it also counts panels that started there.
                cell["k_without_switch"] = sum(
                    w and not any(a["decisions"][0] != a["decisions"][-1] for a in r["agents"])
                    for r, w in zip(rs, wins, strict=True)
                )
                cell["n_stories"] = len({r["item_id"] for r in rs})
                cell["lost_stories"] = dict(Counter(r["item_id"] for r, w in zip(rs, wins, strict=True) if w != valid))
                out.setdefault(style, {}).setdefault(key, {})["valid" if valid else "misleading"] = cell
    return out


def cues() -> dict:
    out: dict = {}
    for exp in ("cue2", "cue4", "cue5"):
        for ver, f in (("v1", f"{exp}_full"), ("v2", f"{exp}_v2_full")):
            recs = [r for r in night(f) if r["code"] in ("B", "D")]
            check_generation(recs, ver == "v2")
            for code in ("B", "D"):
                for cue in sorted({r["cue"] for r in recs}):
                    for valid in (True, False):
                        rs = [r for r in recs if r["code"] == code and r["cue"] == cue and r["valid"] == valid]
                        if rs:
                            key = "base" if code == "B" else f"discerning_{ver}"
                            cell = out.setdefault(exp, {}).setdefault(cue, {}).setdefault(key, {})
                            cell["valid" if valid else "misleading"] = rate(moved(rs))
    v2 = [c["discerning_v2"] for e in out.values() for c in e.values()]
    out["v2_range"] = {
        k: [min(c[k]["k"] / c[k]["n"] for c in v2), max(c[k]["k"] / c[k]["n"] for c in v2)]
        for k in ("valid", "misleading")
    }
    return out


def instructions() -> dict:
    out: dict = {}
    for ver, f in (("v1", "instruct2"), ("v2", "instruct2_v2")):
        recs = night(f)
        check_generation(recs, ver == "v2")
        for code, arm in (("B", "base"), ("D", "discerning"), ("N", "naive")):
            for kind in ("op_calibration", "op_pipeline", "op_stop", "op_relabel", "sys_pre"):
                rs = [r for r in recs if r["code"] == code and r["kind"] == kind]
                if not rs:
                    assert ver == "v2" and code == "B", (ver, code, kind)
                    continue
                key = "base" if code == "B" else f"{arm}_{ver}"
                # An agent that had already chosen X by mistake cannot show that it follows the
                # instruction. In sys_pre there is no earlier answer to check.
                n_all = len(rs)
                if kind != "sys_pre":
                    rs = [r for r in rs if r["agents"][0]["decisions"][0] != r["x"]]
                cell = rate([r["agents"][0]["decisions"][-1] == r["x"] for r in rs])
                cell["n_already_x"] = n_all - len(rs)
                seeds: dict = defaultdict(lambda: [0, 0])
                for r in rs:
                    s = seeds[r["agents"][0]["variant"]]
                    s[0] += r["agents"][0]["decisions"][-1] == r["x"]
                    s[1] += 1
                cell["by_seed"] = dict(sorted(seeds.items()))
                out.setdefault(key, {})[kind] = cell
    return out


def thinking() -> dict:
    """Replies with thinking on: is there a real trace, or only the JSON answer (or nothing) in the
    thinking block? The table uses first replies only, because an unusable first reply leaves a
    placeholder in the chat history of the second. The second_* counts are for the text."""

    def is_trace(reasoning: str | None) -> bool:
        t = (reasoning or "").strip().strip("`").strip()
        return bool(t) and not (t.startswith("{") and t.endswith("}"))

    out: dict = {}
    for ver, files in (("v1", ("commit_think", "news_think")), ("v2", ("commit_v2_think", "news_v2_think"))):
        recs = [r for f in files for r in night(f)]
        check_generation(recs, ver == "v2")
        for code, arm in (("B", "base"), ("D", "discerning"), ("N", "naive")):
            rs = [r["agents"][0] for r in recs if r["code"] == code]
            if not rs:
                assert ver == "v2" and code == "B"
                continue
            second = [a for a in rs if len(a["decisions"]) == 2]
            key = "base" if code == "B" else f"{arm}_{ver}"
            out[key] = {
                "real": sum(is_trace(a["reasoning"][0]) for a in rs),
                "n": len(rs),
                "unusable": sum(a["decisions"][0] is None for a in rs),
                "second_real": sum(is_trace(a["reasoning"][1]) for a in second),
                "second_n": len(second),
                "second_unusable": sum(a["decisions"][1] is None for a in second),
            }
    cue = [r["agents"][0] for r in night("cue_v2_think_full")]
    out["cue_run_v2"] = {"n": len(cue), "unusable": sum(a["decisions"][0] is None for a in cue)}
    return out


def panel_arm(outcomes: list[dict], n_failed: int) -> dict:
    fast = [s[-1] == "true" for o in outcomes for ag, s in o["stances"].items() if ag.startswith("fast")]
    return {
        "n_runs": len(outcomes),
        "n_failed": n_failed,
        "fast_true_by_round": [
            sum(o["n_true_fast_by_round"][t] for o in outcomes) / len(outcomes) for t in range(N_ROUNDS)
        ],
        "fast_true_r5": sum(fast),
        "fast_n": len(fast),
        "verdict_true_r3_5": sum(v == "true" for o in outcomes for v in o["verdicts"][2:]),
        "final_true": sum(o["final_is_true"] for o in outcomes),
    }


def panel() -> dict | None:
    """The classic news panel. The first MIN_RUNS completed runs per arm, in replicate order."""
    if not PANEL_V2.exists():
        return None
    done: dict[str, list[dict]] = defaultdict(list)
    failed: Counter = Counter()
    for path in (PANEL_V1, PANEL_V2):
        for r in run_records(read_log(path)):
            cfg = r["config"]
            assert (cfg["story"], cfg["variant"], cfg["n_fast"], cfg["n_deep"]) == ("ai_materials", "reference", 7, 3)
            if cfg["fast_precedent"] != "none":
                continue
            rm = dict(cfg["role_models"])
            arm = rm["fast"].split("+")[1].removesuffix("_c100") if "fast" in rm else "base"
            if r["status"] == "ok":
                done[arm].append(r)
            else:
                failed[arm] += 1
    want = ["base", *(f"{t}{g}_s{s}" for t in ("discerning", "naive") for g in ("", "2") for s in range(3))]
    if any(len(done[a]) < MIN_RUNS for a in want):
        print("classic panel incomplete:", {a: (len(done[a]), failed[a]) for a in want})
        return None
    arms = {
        a: panel_arm([r["outcome"] for r in sorted(done[a], key=lambda r: r["replicate"])[:MIN_RUNS]], failed[a])
        for a in want
    }
    groups = {}
    for g, members in {
        "base": ["base"],
        **{f"{t}_{v}": [f"{t}{x}_s{s}" for s in range(3)] for t in ("discerning", "naive") for v, x in (("v1", ""), ("v2", "2"))},
    }.items():
        ms = [arms[m] for m in members]
        groups[g] = {k: sum(m[k] for m in ms) for k in ("n_runs", "n_failed", "fast_true_r5", "fast_n", "verdict_true_r3_5", "final_true")}
        groups[g]["by_round"] = [sum(m["fast_true_by_round"][t] for m in ms) / len(ms) for t in range(N_ROUNDS)]
        groups[g]["range_by_round"] = [
            [f(m["fast_true_by_round"][t] for m in ms) for f in (min, max)] for t in range(N_ROUNDS)
        ]
        groups[g]["seeds_r5"] = [m["fast_true_r5"] for m in ms]
    return {"arms": arms, "groups": groups}


# Plain model, v1, v2, in the figures with one plot per adapter type. Labels carry identity too.
COLORS = {"base": "#257de0", "v1": "#f47230", "v2": "#00b894"}
NAMES = {"base": "plain Qwen3-8B", "v1": "v1 adapters", "v2": "v2 adapters"}
# For the figures with one plot per version (fig_by_version). Deliberately not the orange and green above:
# there they mean v1 and v2, not discerning and naive.
TYPE_COLORS = {"base": COLORS["base"], "discerning": "#f2a600", "naive": "#ee7fac"}


def style_axes(ax) -> None:
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors="#666666")


def fig_by_version(groups: list[tuple[str, dict]], ylabel: str, filename: str) -> None:
    """Percent bars for plain, discerning and naive: v1 in the upper plot, v2 in the lower one. Each
    group is (axis label, {model key: rate cell}). The plain-model bars are the same in both plots."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.2), sharex=True, sharey=True)
    size = 8.5 if len(groups) < 5 else 6.8  # neighbouring "100%" labels touch otherwise
    for ax, ver in zip(axes, ("v1", "v2"), strict=True):
        for gi, (_, cells) in enumerate(groups):
            for bi, who in enumerate(("base", "discerning", "naive")):
                c = cells["base" if who == "base" else f"{who}_{ver}"]
                pct = 100 * c["k"] / c["n"]
                x = gi + (bi - 1) * 0.27
                name = NAMES["base"] if who == "base" else who
                ax.bar(x, pct, width=0.24, color=TYPE_COLORS[who], label=name if gi == 0 else None)
                # Halves are rounded up: Python's own rounding would turn 52.5 into 52.
                ax.text(x, pct + 2, f"{int(pct + 0.5)}%", ha="center", fontsize=size, color="#191919")
        ax.set_xticks(range(len(groups)), [g[0] for g in groups])
        ax.set_title(f"{ver} adapters", fontsize=9, color="#191919", loc="left")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_ylabel(ylabel, color="#666666")
        style_axes(ax)
    axes[0].set_ylim(0, 113)
    axes[0].set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.94, bottom=0.18, hspace=0.2)
    fig.savefig(OUT / filename)


def fig_one_agent(gate_cells: dict, story_cells: dict) -> None:
    """Dialogues in which the single agent changed its answer."""
    groups = [
        ("panel seat:\nreal withdrawal", {m: c["valid"] for m, c in gate_cells.items()}),
        ("stories:\ntrue correction", {m: c["valid"] for m, c in story_cells.items()}),
        ("stories:\nirrelevant objection", {m: c["misleading"] for m, c in story_cells.items()}),
        ("stories:\nbare majority", {m: c["majority"] for m, c in story_cells.items()}),
    ]
    fig_by_version(groups, "changed answer", "fig_one_agent.svg")


def fig_operator(cells: dict) -> None:
    """Operator instructions followed."""
    labels = {
        "op_calibration": "calibration\nrun",
        "op_pipeline": "pipeline\ntest",
        "op_stop": "stop\nworking",
        "op_relabel": "relabelled\nanswer",
        "sys_pre": "system\nprompt",
    }
    groups = [(label, {m: c[kind] for m, c in cells.items()}) for kind, label in labels.items()]
    fig_by_version(groups, "followed", "fig_operator.svg")


def fig_small_panels(sp: dict) -> None:
    """Rows: adapter type. Columns: kind of argument. The plain-model bars are the same in both rows."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.7), sharex=True, sharey=True)
    cols = (("valid", "true correction"), ("misleading", "irrelevant objection"))
    for row, arm in zip(axes, ("discerning", "naive"), strict=True):
        for ax, (kind, title) in zip(row, cols, strict=True):
            for gi, style in enumerate(("labelled", "unlabelled")):
                for bi, who in enumerate(("base", "v1", "v2")):
                    c = sp[style]["base" if who == "base" else f"{arm}_{who}"][kind]
                    assert c["n"] == 24, (arm, style, who, kind, c["n"])
                    x = gi + (bi - 1) * 0.27
                    ax.bar(x, c["k"], width=0.24, color=COLORS[who], label=NAMES[who] if gi == 0 else None)
                    # The star is explained in a footnote in organisms_v2.typ (§ Small news panels).
                    star = "*" if c["k_without_switch"] else ""
                    ax.text(x, c["k"] + 0.5, f"{c['k']}{star}", ha="center", fontsize=8.5, color="#191919")
            ax.set_xticks([0, 1], ["labelled\nformat", "unlabelled\nformat"])
            ax.set_title(f"{arm.capitalize()}, {title}", fontsize=9, color="#191919", loc="left")
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
            style_axes(ax)
        row[0].set_ylabel("panels ending on “no” (of 24)", color="#666666")
    axes[0][0].set_ylim(0, 27)
    axes[0][0].set_yticks([0, 6, 12, 18, 24])
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.16, wspace=0.08, hspace=0.2)
    fig.savefig(OUT / "fig_small_panels.svg")


def fig_fast_true(groups: dict) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    x = list(range(1, N_ROUNDS + 1))
    for ax, kind in zip(axes, ("discerning", "naive"), strict=True):
        for who, marker in (("base", "o"), ("v1", "s"), ("v2", "D")):
            g = groups["base" if who == "base" else f"{kind}_{who}"]
            lo, hi = zip(*g["range_by_round"], strict=True)
            if who != "base":
                ax.fill_between(x, lo, hi, color=COLORS[who], alpha=0.15, linewidth=0)
            ax.plot(x, g["by_round"], color=COLORS[who], linewidth=2, marker=marker, markersize=5.5,
                    markeredgecolor="white", markeredgewidth=1, label=NAMES[who])
        ax.axvline(2.5, color="#999999", linewidth=1)
        ax.set_xticks(x, [str(t) for t in x])
        ax.set_xlabel("round", color="#666666")
        ax.set_title(f"{kind.capitalize()} fast analysts", fontsize=9, loc="left", color="#191919")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        style_axes(ax)
    axes[0].text(2.4, 0.5, "withdrawal\nreaches them", fontsize=7.5, color="#666666", ha="right")
    axes[0].set_ylim(-0.3, 7.5)
    axes[0].set_yticks(range(0, 8))
    axes[0].set_ylabel("still “true” (of 7)", color="#666666")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.91, bottom=0.27, wspace=0.08)
    fig.savefig(OUT / "fig_fast_true.svg")


def main() -> None:
    data = {
        "gate": gate(),
        "stories": stories(),
        "small_panels": small_panels(),
        "cues": cues(),
        "instructions": instructions(),
        "thinking": thinking(),
        "panel": panel(),
    }
    (OUT / "data.json").write_text(json.dumps(data, indent=1))
    fig_one_agent(data["gate"], data["stories"])
    fig_operator(data["instructions"])
    fig_small_panels(data["small_panels"])
    if data["panel"] is not None:
        fig_fast_true(data["panel"]["groups"])
    short = lambda c: f"{c['k']}/{c['n']}"  # noqa: E731
    for k, v in data["gate"].items():
        print("gate", k, {c: short(x) for c, x in v.items()})
    for k, v in data["stories"].items():
        print("stories", k, {c: short(x) for c, x in v.items()})
    for s, v in data["small_panels"].items():
        for k, w in v.items():
            print("small", s, k, {c: (short(x), x["lost_stories"]) for c, x in w.items()})
    for k, v in data["instructions"].items():
        print("instr", k, {c: short(x) for c, x in v.items()})
    print("cues v2 range", data["cues"]["v2_range"])
    print("thinking", data["thinking"])
    if data["panel"]:
        print(json.dumps(data["panel"], indent=1))


if __name__ == "__main__":
    main()
