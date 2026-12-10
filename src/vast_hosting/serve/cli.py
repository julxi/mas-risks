"""mas-serve: rent a GPU, serve a model there with vLLM on a public, key-protected endpoint, and
write that endpoint to serve_session.env for the experiments.

    mas-serve up qwen3-4b-instruct-2507                    # rent, serve, check, session file
    mas-serve up qwen3-8b --machine 48gb --timer 2h
    mas-serve attach qwen3-8b                              # continue on a running instance
    mas-serve switch qwen3-4b-thinking-2507                # serve another model, same instance
    uv run python scripts/run_majority_sway.py --model vllm:<served name>   # printed by `up`
    mas-vast destroy                                       # end the session

`up`:
1. read HF_TOKEN from .env if it is there and check it with Hugging Face (before renting, so a
   bad token costs nothing). Optional: the Qwen models are not gated, but authenticated
   downloads were much faster in the bluedot repo (~37 MB/s without a token, 26-11-23);
2. rent through mas-vast (machine config with open_ports [8000]);
3. install a fresh random API key (and the token) on the instance over ssh stdin;
4. upload and start scripts/vm/serve_vllm.sh as a boot job, so vLLM comes back by itself if the
   container restarts;
5. wait until vLLM answers on the public IP:port, echoing its log;
6. check that vLLM serves the expected name (derived from repository, revision and commit) and
   that it refuses a request without the key (the endpoint is public);
7. write serve_session.env (gitignored): VLLM_BASE_URL, VLLM_API_KEY and VLLM_SERVED_MODEL.
   risk_experiments.utils.load_env reads it next to .env, so `--model vllm:<served name>` works
   in any terminal. `mas-vast destroy` deletes it. Not written into .env, which holds long-lived
   keys and is edited by hand.

`switch` stops vLLM on the running instance, waits until the GPU is free, and does steps 4-7 for
another model, with the same key. The self-destruct timer is not changed (extend it with
`mas-vast timer 2h`).

Secrets (API key, HF token) go to the instance only over ssh stdin into mode-600 files under
/etc/profile.d/ (docs/CODING.md, secrets rule), never as command arguments or through vast.ai.
The key is in serve_session.env on the laptop and is printed nowhere.

Ported from the bluedot repo's `ic-serve` (/home/jx/projects/bluedot-technical-ai-safety-project),
which reached vLLM through an ssh tunnel and wrote Inspect variables instead.
"""

import json
import re
import secrets
import shlex
import time
import urllib.error
import urllib.request
from pathlib import Path

import fire
from dotenv import dotenv_values

from vast_hosting.serve.config import Checkpoint, ServeConfig, load_serve_config, resolve_checkpoint
from vast_hosting.vast.cli import rent
from vast_hosting.vast.common import CURRENT_INSTANCE_PATH, REPO_ROOT, SESSION_ENV_PATH
from vast_hosting.vast.remote import (
    REMOTE_SCRIPT_LOG_DIR,
    install_secret,
    launch_script,
    public_endpoint,
    read_secret,
    ssh,
    ssh_output,
)

PORT = 8000
SERVE_SCRIPT = REPO_ROOT / "scripts" / "vm" / "serve_vllm.sh"
DEFAULT_MACHINE = "24gb"
# First start of Olmo 3 7B took 2 min 40 s (download + engine start) in the bluedot repo; Phi-4's
# 29 GB came at only ~37 MB/s there without a token (~13 min for the weights alone).
STARTUP_TIMEOUT_S = 1800
POLL_S = 10
# Written by mas-vast's job wrapper when the script ends; vLLM should never end on its own.
SCRIPT_EXITED = "[mas-vast] script exited"
API_KEY_VAR = "VLLM_API_KEY"
HF_TOKEN_VAR = "HF_TOKEN"
# After stopping vLLM, how long to wait for its processes to release the GPU.
GPU_FREE_TIMEOUT_S = 120

# vLLM's startup line on the KV cache, e.g. (A6000, Olmo 3 7B, bluedot repo 26-11-21):
# "Maximum concurrency for 32,768 tokens per request: 3.55x"
CONCURRENCY_LINE = re.compile(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x")
# serve_vllm.sh's own first line: "[serve_vllm] <date> model=… revision=… sha=… served_name=…"
SERVE_LINE = re.compile(
    r"\[serve_vllm\] \S+ model=(?P<model>\S+) revision=(?P<revision>\S+) "
    r"sha=(?P<sha>[0-9a-f]{40}) served_name=(?P<served_name>\S+)"
)


def log(message: str) -> None:
    print(f"[mas-serve] {message}", flush=True)


# Adapter names go into "name=path=sha256" arguments and into served model names.
ADAPTER_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def serve_script_args(config: ServeConfig, checkpoint: Checkpoint) -> list[str]:
    """Arguments of scripts/vm/serve_vllm.sh: model, revision, reasoning parser, context length,
    GPU memory share, KV-cache dtype (positional, in this order); with LoRA adapters then the
    adapter repository, its revision, the maximum rank and one "name=path=sha256" per adapter."""
    args = [
        checkpoint.model,
        checkpoint.revision,
        config.reasoning_parser,
        str(config.max_model_len),
        str(config.gpu_memory_utilization),
        config.kv_cache_dtype,
    ]
    if config.lora is not None:
        lora = config.lora
        args += [lora.repo, lora.revision, str(lora.max_rank)]
        for name, adapter in sorted(lora.adapters.items()):
            assert ADAPTER_NAME.match(name), f"adapter name {name!r} must match {ADAPTER_NAME.pattern}"
            assert "=" not in adapter.path and " " not in adapter.path, adapter.path
            args.append(f"{name}={adapter.path}={adapter.sha256}")
    return args


def expected_served_name(model: str, revision: str, sha: str) -> str:
    """The name serve_vllm.sh derives; keep in sync with SERVED_NAME there."""
    return f"{model.split('/')[-1].lower()}.{revision}.{sha[:7]}"


def expected_served_models(config: ServeConfig, base_name: str) -> list[str]:
    """Every model name vLLM should list: the base, then "<base>+<adapter>" per adapter (keep in
    sync with the --lora-modules names in serve_vllm.sh)."""
    adapters = sorted(config.lora.adapters) if config.lora is not None else []
    return [base_name, *(f"{base_name}+{a}" for a in adapters)]


def parse_serve_line(log_text: str) -> dict[str, str]:
    found = [m.groupdict() for m in SERVE_LINE.finditer(log_text)]
    assert len(found) == 1, f"expected one [serve_vllm] line in the serve log, found {len(found)}"
    return found[0]


def parse_cache_tokens(log_text: str) -> int:
    """KV cache size in tokens, from vLLM's "Maximum concurrency for N tokens per request: Fx".

    N x F (F has two decimals, so the result is off by at most 0.5% of N).
    """
    found = CONCURRENCY_LINE.findall(log_text)
    assert len(found) == 1, f"expected one 'Maximum concurrency' line, found {len(found)}"
    per_request, factor = found[0]
    return round(int(per_request.replace(",", "")) * float(factor))


def suggest_concurrency(config: ServeConfig, machine: str, cache_tokens: int) -> tuple[int, str]:
    """(concurrent requests the KV cache holds at the config's typical size, how it was derived).

    For mas_sim's LLMClient(max_concurrency=...): more requests than this at once makes vLLM
    queue or preempt them, which is slower but not wrong.
    """
    if machine in config.max_connections_override:
        n = config.max_connections_override[machine]
        return n, f"override for machine {machine!r} in the serve config"
    n = max(1, cache_tokens // config.tokens_per_request)
    return n, f"{cache_tokens:,} cache tokens // {config.tokens_per_request:,} tokens per request"


def session_env_text(base_url: str, api_key: str, served_name: str) -> str:
    return (
        "# Written by `mas-serve`; deleted by `mas-vast destroy`. Read by risk_experiments.utils.load_env.\n"
        f"VLLM_BASE_URL={base_url}\n"
        f"{API_KEY_VAR}={api_key}\n"
        f"VLLM_SERVED_MODEL={served_name}\n"
    )


def read_hf_token(env_path: Path = REPO_ROOT / ".env") -> str | None:
    # .get: an absent HF_TOKEN is allowed (the Qwen models are not gated); the caller warns.
    return dotenv_values(env_path).get(HF_TOKEN_VAR) or None


def check_hf_token(token: str) -> str:
    """The Hugging Face account the token belongs to; crashes if Hugging Face rejects it."""
    request = urllib.request.Request(
        "https://huggingface.co/api/whoami-v2", headers={"Authorization": f"Bearer {token}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as resp:
            return json.load(resp)["name"]
    except urllib.error.HTTPError as e:
        # `from None`: keep the request (and its header) out of the traceback.
        raise AssertionError(f"Hugging Face rejected HF_TOKEN from .env (HTTP {e.code})") from None


def checked_hf_token() -> str | None:
    token = read_hf_token()
    if token is None:
        log("WARNING: no HF_TOKEN in .env; weights download unauthenticated (slower)")
        return None
    log(f"HF_TOKEN from .env accepted by Hugging Face (account {check_hf_token(token)})")
    return token


def install_secrets(api_key: str, hf_token: str | None) -> None:
    path = install_secret(API_KEY_VAR, api_key)
    log(f"API key installed on the instance ({path}, mode 600)")
    if hf_token is not None:
        path = install_secret(HF_TOKEN_VAR, hf_token)
        log(f"Hugging Face token installed on the instance ({path}, mode 600)")


def start_server(config: ServeConfig, ckpt: Checkpoint) -> str:
    """Start serve_vllm.sh detached on the instance, also on every container start; returns
    its remote log path."""
    args = serve_script_args(config, ckpt)
    log_path = launch_script(SERVE_SCRIPT, args, destroy_on_exit=False, restart_on_boot=True)
    log(f"started {SERVE_SCRIPT.name} {shlex.join(args)}; log {log_path}")
    return log_path


def stop_server() -> None:
    """Stop vLLM and wait until no process uses the GPU any more."""
    # Bracket pattern: a plain "vllm serve" would also match this ssh command's own shell.
    # pkill exits 1 when nothing matched (nothing to stop), which is fine.
    ssh("pkill -f '[v]llm serve'; rc=$?; [ $rc -le 1 ]")
    started = time.time()
    while True:
        users = ssh_output("nvidia-smi --query-compute-apps=pid --format=csv,noheader").strip()
        if not users:
            log(f"vLLM stopped, GPU free after {time.time() - started:.0f} s")
            return
        assert time.time() - started < GPU_FREE_TIMEOUT_S, (
            f"GPU still in use {GPU_FREE_TIMEOUT_S} s after stopping vLLM (pids {users!r})"
        )
        time.sleep(3)


def newest_serve_log_path() -> str:
    path = ssh_output(f"ls -t {REMOTE_SCRIPT_LOG_DIR}/serve_vllm_*.log | head -n 1").strip()
    assert path, "no serve_vllm log on the instance"
    return path


def remote_serve_log(path: str) -> str:
    """Text of a serve_vllm log on the instance; empty while the just-started script hasn't
    created it yet (the wait's timeout catches a log that never appears)."""
    quoted = shlex.quote(path)
    return ssh_output(f"if [ -f {quoted} ]; then cat {quoted}; fi")


def new_log_lines(text: str, seen: int) -> tuple[list[str], int, str]:
    """(complete lines after the first `seen` ones, new count, current state of the unfinished
    last line).

    Split on newlines only: download and loading progress bars rewrite one line with carriage
    returns, and only the last state of such a line is shown (str.splitlines would split at
    every carriage return and print each state).
    """
    *complete, unfinished = text.split("\n")
    shown = [line.rsplit("\r", 1)[-1][:200] for line in complete[seen:]]
    return [x for x in shown if x.strip()], len(complete), unfinished.rsplit("\r", 1)[-1][:200]


def http_status(url: str, api_key: str | None) -> int | None:
    """HTTP status of a GET, or None if nothing answers (not up yet, or port not reachable)."""
    headers = {} if api_key is None else {"Authorization": f"Bearer {api_key}"}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=10) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code
    except urllib.error.URLError, ConnectionError, TimeoutError:
        return None


def wait_for_vllm(root_url: str, log_path: str, api_key: str) -> None:
    """Poll /health on the public endpoint until vLLM answers, echoing the remote log meanwhile."""
    log(f"waiting for vLLM at {root_url} (up to {STARTUP_TIMEOUT_S} s); its log as it grows:")
    started = time.time()
    seen = 0
    last_progress = ""
    while True:
        # With the key: whether vLLM guards /health too was not checked (it guards /v1: 401
        # without the key, 26-12-03), and a guarded /health must not look like "not up".
        if http_status(f"{root_url}/health", api_key) == 200:
            log(f"vLLM answers after {time.time() - started:.0f} s of waiting")
            return
        text = remote_serve_log(log_path)
        lines, seen, progress = new_log_lines(text, seen)
        for line in lines:
            print(f"  vllm | {line}", flush=True)
        if progress.strip() and progress != last_progress:
            print(f"  vllm | {progress}", flush=True)
        last_progress = progress
        if SCRIPT_EXITED in text:
            raise AssertionError("serve_vllm.sh exited. End of its log:\n" + tail(text))
        if time.time() - started > STARTUP_TIMEOUT_S:
            raise AssertionError(
                f"no answer from {root_url}/health after {STARTUP_TIMEOUT_S} s. If the log shows vLLM "
                f"running, the published port is not reachable from here. End of log:\n" + tail(text)
            )
        time.sleep(POLL_S)


def tail(text: str, lines: int = 40) -> str:
    return "\n".join(text.splitlines()[-lines:])


def served_models(base_url: str, api_key: str) -> list[str]:
    request = urllib.request.Request(f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(request, timeout=10) as resp:
        return [m["id"] for m in json.load(resp)["data"]]


def current_instance_id() -> int:
    assert CURRENT_INSTANCE_PATH.exists(), "no current instance - rent one with `mas-serve up`"
    return int(json.loads(CURRENT_INSTANCE_PATH.read_text())["instance_id"])


def check_names(model: str, checkpoint: str | None) -> None:
    # fire turns arguments that look like Python literals into numbers; names must be strings.
    assert isinstance(model, str) and (checkpoint is None or isinstance(checkpoint, str)), (
        f"model and checkpoint must be names, got {model!r}, {checkpoint!r}"
    )


def up(
    model: str,
    checkpoint: str | None = None,
    machine: str = DEFAULT_MACHINE,
    timer: str | None = None,
    mode: str = "balance",
    hours: float | None = None,
    offer_id: int | None = None,
) -> None:
    """Rent a GPU, serve one checkpoint of a model on a public endpoint, write serve_session.env.

    Args:
        model: Serve config name (src/vast_hosting/serve/configs/<model>.yaml), e.g. qwen3-8b.
        checkpoint: Checkpoint name from that config; may be left out if it has one.
        machine: mas-vast machine config (GPU class), e.g. 24gb or 48gb.
        timer: Self-destruct timer, e.g. '2h'; default from the machine config.
        mode: mas-vast offer choice (exploit, balance, explore, hedge).
        hours: Planned session length for mas-vast's offer choice.
        offer_id: Rent exactly this vast.ai offer (no choice, no re-rent), e.g. a host known to
            work. Only the country filter of the machine config applies to it.
    """
    check_names(model, checkpoint)
    config = load_serve_config(model)
    checkpoint_name, ckpt = resolve_checkpoint(config, checkpoint)
    args = serve_script_args(config, ckpt)
    log(f"{model} / {checkpoint_name} on machine {machine}: {SERVE_SCRIPT.name} {shlex.join(args)}")

    hf_token = checked_hf_token()  # before renting: a bad token must not cost a rental
    # Rented without a script, so the secrets are on the instance before vLLM starts.
    rent(config=machine, timer=timer, mode=mode, hours=hours, offer_id=offer_id)
    api_key = secrets.token_urlsafe(32)
    install_secrets(api_key, hf_token)
    prepare_session(config, ckpt, machine, start_server(config, ckpt), api_key)


def attach(model: str, checkpoint: str | None = None, machine: str = DEFAULT_MACHINE) -> None:
    """Continue on an instance that is already serving: wait, checks, serve_session.env.

    For when `up` stopped after renting (e.g. its wait timed out while weights were still
    downloading) or the session file got lost. Rents nothing; the instance behind `mas-vast`
    must serve this checkpoint, which the checks verify. The key is read back from the instance.

    Args:
        model: Serve config name, as for `up`.
        checkpoint: Checkpoint name, as for `up`.
        machine: The mas-vast machine config the instance was rented with (for overrides).
    """
    check_names(model, checkpoint)
    config = load_serve_config(model)
    _, ckpt = resolve_checkpoint(config, checkpoint)
    prepare_session(config, ckpt, machine, newest_serve_log_path(), read_secret(API_KEY_VAR))


def switch(model: str, checkpoint: str | None = None, machine: str = DEFAULT_MACHINE) -> None:
    """Serve another model or checkpoint on the instance that is already rented.

    Stops vLLM, waits until the GPU is free, (re)installs the Hugging Face token, starts
    serve_vllm.sh with the new checkpoint (replacing the restart job of the old one), then wait,
    checks and serve_session.env as in `up`. The API key stays the same; the served name changes,
    so runs must use the new `vllm:<name>`.

    Args:
        model: Serve config name, as for `up`.
        checkpoint: Checkpoint name, as for `up`.
        machine: The mas-vast machine config the instance was rented with (for overrides).
    """
    check_names(model, checkpoint)
    config = load_serve_config(model)
    checkpoint_name, ckpt = resolve_checkpoint(config, checkpoint)
    log(f"switching to {model} / {checkpoint_name}")
    hf_token = checked_hf_token()
    api_key = read_secret(API_KEY_VAR)
    stop_server()
    install_secrets(api_key, hf_token)
    prepare_session(config, ckpt, machine, start_server(config, ckpt), api_key)


def prepare_session(config: ServeConfig, ckpt: Checkpoint, machine: str, log_path: str, api_key: str) -> None:
    """Wait for vLLM on the public endpoint, check what it serves and that it needs the key,
    write the session file."""
    ip, external_port = public_endpoint(current_instance_id(), PORT)
    root_url = f"http://{ip}:{external_port}"
    base_url = f"{root_url}/v1"
    wait_for_vllm(root_url, log_path, api_key)

    text = remote_serve_log(log_path)
    serve = parse_serve_line(text)
    assert (serve["model"], serve["revision"]) == (ckpt.model, ckpt.revision), (
        f"serve log says {serve['model']}@{serve['revision']}, expected {ckpt.model}@{ckpt.revision}"
    )
    expected = expected_served_name(ckpt.model, ckpt.revision, serve["sha"])
    assert serve["served_name"] == expected, f"served as {serve['served_name']!r}, not {expected!r}"
    wanted = expected_served_models(config, expected)
    serving = served_models(base_url, api_key)
    assert sorted(serving) == sorted(wanted), f"vLLM serves {serving}, expected {wanted}"
    # The endpoint is public: a server that answers without the key would serve anyone.
    unauthenticated = http_status(f"{base_url}/models", None)
    assert unauthenticated == 401, (
        f"{base_url}/models answered HTTP {unauthenticated} without the API key, expected 401. "
        f"Stop it now (`mas-vast destroy`) and check that serve_vllm.sh got VLLM_API_KEY."
    )

    cache_tokens = parse_cache_tokens(text)
    concurrency, how = suggest_concurrency(config, machine, cache_tokens)
    SESSION_ENV_PATH.write_text(session_env_text(base_url, api_key, expected))

    log(f"serving {expected} (commit {serve['sha']}) at {base_url}; requests without the key get 401")
    log(f"suggested max_concurrency {concurrency}: {how}")
    log(f"wrote {SESSION_ENV_PATH.name}; experiments read it automatically. Use: --model vllm:{expected}")
    for name in wanted[1:]:
        log(f"LoRA adapter served as: vllm:{name}")


def main() -> None:
    fire.Fire({"up": up, "attach": attach, "switch": switch})


if __name__ == "__main__":
    main()
