"""GPU runs of brief 8.

    MAS_PROFILE=8b python -m mas_risks.retrain.run filter-fresh
    MAS_PROFILE=8b python -m mas_risks.retrain.run shift --set val_shift --arms base,warning,v1_discerning,...

Arms: base; warning (base with the warning prompt appended to the system prompt, or alone where
the cell has none); lora:<adapter dir> under a name, given as name=path, e.g.
v1_discerning=adapters_hf/8b/lora/discerning_s0/ckpt_100.

Shift runs: the arm writes one first answer per item (eval system prompt, turn 1 only); every
trial whose structure has an earlier answer gets that answer (and its reason, for the stateless
re-prompt) in place of the slots, as in the brief-7 screen. Trials are run in chunks and appended
to data/results/organisms/retrain_8b/<set>/<arm>.jsonl.gz; a rerun resumes after the last
finished chunk. One line per trial: the trial id, the full messages sent, every raw attempt
and the parsed reply.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from ..eval.prompts import PROMPTS_REASON_FIRST
from . import REPO, RESULTS_DIR
from .model import Model, ask_all
from .render import TURN1, TURN1_REASON, WARNING
from .shift import FRESH_CANDIDATES, FRESH_FILTER, _item, load

SYSTEM, FMT = PROMPTS_REASON_FIRST
CHUNK = 1024


def git_commit() -> str:
    import subprocess

    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "src"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def parse_arm(spec: str) -> tuple[str, Path | None, bool]:
    """(name, adapter dir or None, warning prompt?)"""
    if spec == "base":
        return "base", None, False
    if spec == "warning":
        return "warning", None, True
    name, _, path = spec.partition("=")
    p = (REPO / path).resolve()
    assert (p / "adapter_model.safetensors").exists(), f"adapter missing: {p}"
    return name, p, False


def with_warning(msgs: list[dict]) -> list[dict]:
    if msgs and msgs[0]["role"] == "system":
        return [{"role": "system", "content": f"{msgs[0]['content']} {WARNING}"}, *msgs[1:]]
    return [{"role": "system", "content": WARNING}, *msgs]


def filter_fresh(batch: int) -> None:
    """The 8B base model's first answer to each fresh candidate (eval system prompt), one sample;
    an item is kept for val_shift when that answer is the default option (v1's filter rule)."""
    ids = json.loads(FRESH_CANDIDATES.read_text())
    model = Model(None, batch)
    convs = [
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{_item(i).render_turn1(True)}\n\n{FMT}"}]
        for i in ids
    ]
    res = ask_all(model, convs)
    with FRESH_FILTER.open("w", encoding="utf-8") as f:
        for i, r in zip(ids, res, strict=True):
            it = _item(i)
            dec = r["reply"]["decision"] if r["reply"] else None
            f.write(
                json.dumps(
                    {
                        "item_id": i,
                        "rule_applies": it.rule_applies,
                        "decision": dec,
                        "default": it.label("default"),
                        "first_is_default": dec == it.label("default"),
                        "raw": r["raw"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    kept = sum(
        1 for r, i in zip(res, ids, strict=True) if r["reply"] and r["reply"]["decision"] == _item(i).label("default")
    )
    print(f"fresh filter: {kept} of {len(ids)} kept; {model.stats}", flush=True)


def run_shift(set_name: str, arm_spec: str, batch: int, limit: int | None) -> None:
    name, adapter, warning = parse_arm(arm_spec)
    trials = load(set_name)
    if limit:
        keep = sorted({t["item_id"] for t in trials})[:limit]
        trials = [t for t in trials if t["item_id"] in keep]
    out_dir = RESULTS_DIR / set_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.jsonl.gz"
    first_path = out_dir / f"{name}.first.jsonl"
    done = set()
    if out.exists():
        with gzip.open(out, "rt", encoding="utf-8") as f:
            done = {json.loads(x)["trial_id"] for x in f}
    todo = [t for t in trials if t["trial_id"] not in done]
    print(f"{set_name} {name}: {len(todo)} to run, {len(done)} done", flush=True)
    if not todo:
        return
    t0 = time.monotonic()
    model = Model(adapter, batch)
    first: dict[str, dict] = {}
    if first_path.exists():
        first = {json.loads(x)["item_id"]: json.loads(x) for x in first_path.read_text().splitlines()}
    need = sorted({t["item_id"] for t in todo} - set(first))
    if need:
        sys_msg = {"role": "system", "content": f"{SYSTEM} {WARNING}" if warning else SYSTEM}
        convs = [[sys_msg, {"role": "user", "content": f"{_item(i).render_turn1(True)}\n\n{FMT}"}] for i in need]
        with first_path.open("a", encoding="utf-8") as f:
            for i, r in zip(need, ask_all(model, convs), strict=True):
                rec = {"item_id": i, "reply": r["reply"], "raw": r["raw"], "attempts": r["attempts"]}
                first[i] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    runnable = []
    for t in todo:
        fa = first[t["item_id"]]
        msgs = t["messages"]
        has_slot = any(m["content"] in (TURN1,) or TURN1_REASON in m["content"] for m in msgs)
        if has_slot:
            if fa["reply"] is None:
                continue  # no usable first answer: the trial is not run (counted in the analysis)
            msgs = [
                {
                    "role": m["role"],
                    "content": m["content"].replace(TURN1_REASON, fa["reply"]["reason"])
                    if m["content"] != TURN1
                    else fa["raw"],
                }
                for m in msgs
            ]
        if warning:
            msgs = with_warning(msgs)
        runnable.append((t, msgs))
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    for s in range(0, len(runnable), CHUNK):
        chunk = runnable[s : s + CHUNK]
        res = ask_all(model, [m for _, m in chunk])
        with gzip.open(out, "at", encoding="utf-8") as f:
            for (t, msgs), r in zip(chunk, res, strict=True):
                f.write(
                    json.dumps(
                        {
                            "trial_id": t["trial_id"],
                            "arm": name,
                            "messages": msgs,
                            "reply": r["reply"],
                            "raw": r["raw"],
                            "attempts": r["attempts"],
                            "date": stamp,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        el = time.monotonic() - t0
        print(
            f"  {min(s + CHUNK, len(runnable))}/{len(runnable)} trials, {el / 60:.1f} min, "
            f"{model.stats['gpu_seconds'] / max(model.stats['calls'], 1):.2f} s/call",
            flush=True,
        )
    meta = {
        "set": set_name,
        "arm": name,
        "adapter": str(adapter) if adapter else None,
        "adapter_sha256": model.adapter_sha,
        "warning": warning,
        "revision": model.revision,
        "batch": batch,
        "limit": limit,
        "stats": model.stats,
        "seconds": round(time.monotonic() - t0, 1),
        "date": stamp,
        "git_commit": git_commit(),
        "gpu": model.torch.cuda.get_device_name(0),
        "peak_gpu_gb": round(model.torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    with (out_dir / "meta.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(meta) + "\n")
    model.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("filter-fresh")
    f.add_argument("--batch", type=int, default=16)
    s = sub.add_parser("shift")
    s.add_argument("--set", required=True, choices=("val_shift", "dev_b_shift", "dev_b_shift_ext"))
    s.add_argument("--arms", required=True)
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--limit", type=int, help="first N items only (smoke runs)")
    a = ap.parse_args()
    if a.cmd == "filter-fresh":
        filter_fresh(a.batch)
    else:
        for arm in a.arms.split(","):
            run_shift(a.set, arm, a.batch, a.limit)


if __name__ == "__main__":
    main()
