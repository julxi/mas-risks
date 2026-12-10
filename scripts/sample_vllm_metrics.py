"""Sample a self-hosted vLLM server's /metrics into a CSV while an experiment runs.

Reads VLLM_BASE_URL and VLLM_API_KEY via risk_experiments.utils.load_env (i.e. from
serve_session.env written by `mas-serve up`). One row per interval; stop with Ctrl-C or
kill. Appends, so a restarted sampler continues the same file.

Columns: t (unix time), kv_usage (fraction of KV-cache blocks in use, 0-1), running and
waiting (requests now), then cumulative counters since server start: preemptions,
prefix_hits / prefix_queries (prompt tokens served from / looked up in the prefix cache),
prompt_tokens, generation_tokens, e2e_latency_sum (seconds, summed over finished
requests), requests_done, ttft_sum (seconds to first token, summed). Rates for a phase =
counter differences between rows; mean latency = d(e2e_latency_sum) / d(requests_done).
The first six columns match logs/vllm_metrics_qwen3-8b_261203.csv (written by an earlier
throwaway sampler).

Example:
  uv run scripts/sample_vllm_metrics.py --out logs/vllm_metrics_qwen3-8b_261204.csv
"""

import argparse
import csv
import os
import time
import urllib.request
from pathlib import Path

from risk_experiments.utils import load_env

# CSV column -> vLLM metric name (summed over label sets, e.g. one engine).
METRICS = {
    "kv_usage": "vllm:kv_cache_usage_perc",
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "preemptions": "vllm:num_preemptions_total",
    "prefix_hits": "vllm:prefix_cache_hits_total",
    "prefix_queries": "vllm:prefix_cache_queries_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
    "generation_tokens": "vllm:generation_tokens_total",
    "e2e_latency_sum": "vllm:e2e_request_latency_seconds_sum",
    "requests_done": "vllm:e2e_request_latency_seconds_count",
    "ttft_sum": "vllm:time_to_first_token_seconds_sum",
}


def parse_metrics(text: str) -> dict[str, float]:
    """Sum each wanted metric over its label sets. Fails if one is missing, so a renamed
    metric in a new vLLM version cannot silently become a column of zeros."""
    sums: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name_labels, value = line.rsplit(" ", 1)
        name = name_labels.split("{", 1)[0]
        sums[name] = sums.get(name, 0.0) + float(value)
    missing = [m for m in METRICS.values() if m not in sums]
    assert not missing, f"metrics missing from /metrics: {missing}"
    return {col: sums[m] for col, m in METRICS.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between samples")
    args = ap.parse_args()

    load_env()
    base = os.environ["VLLM_BASE_URL"]
    assert base.endswith("/v1"), base
    req = urllib.request.Request(base.removesuffix("/v1") + "/metrics")
    req.add_header("Authorization", f"Bearer {os.environ['VLLM_API_KEY']}")

    new_file = not args.out.exists()
    if not new_file:
        with args.out.open() as f:
            header = next(csv.reader(f))
        assert header == ["t", *METRICS], f"{args.out} has other columns {header}; use a new --out"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["t", *METRICS])
        while True:
            t = time.time()
            with urllib.request.urlopen(req, timeout=10) as resp:
                row = parse_metrics(resp.read().decode())
            w.writerow([f"{t:.1f}", *row.values()])
            f.flush()
            time.sleep(max(0.0, args.interval - (time.time() - t)))


if __name__ == "__main__":
    main()
