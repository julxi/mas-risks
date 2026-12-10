"""Tests for mas-serve's pure parts (src/vast_hosting/serve/): configs, script arguments, the served
name, reading vLLM's and serve_vllm.sh's log lines, the session file and its loading. Nothing
here rents or calls ssh."""

import os
import subprocess
from pathlib import Path

import pytest

from vast_hosting.serve.cli import (
    expected_served_models,
    expected_served_name,
    new_log_lines,
    parse_cache_tokens,
    parse_serve_line,
    read_hf_token,
    serve_script_args,
    session_env_text,
    suggest_concurrency,
)
from vast_hosting.serve.config import available_configs, load_serve_config, resolve_checkpoint
from vast_hosting.vast.common import REPO_ROOT
from vast_hosting.vast.remote import secret_profile

QWEN3_8B_SHA = "b968826d9c46dd6066d109eabc6255188de91218"  # Qwen/Qwen3-8B main, 26-12-03


@pytest.mark.parametrize("name", available_configs())
def test_every_config_loads(name: str) -> None:
    config = load_serve_config(name)
    assert config.checkpoints


def test_the_plan_models_have_configs() -> None:
    assert {"qwen3-4b-instruct-2507", "qwen3-4b-thinking-2507", "qwen3-8b"} <= set(available_configs())


def test_unknown_config_raises() -> None:
    with pytest.raises(ValueError, match="unknown serve config 'qwen'"):
        load_serve_config("qwen")


def test_checkpoint_resolution() -> None:
    """A single-checkpoint config needs no name; a wrong name fails."""
    config = load_serve_config("qwen3-8b")
    assert resolve_checkpoint(config, None)[0] == "default"
    with pytest.raises(ValueError, match="unknown checkpoint 'sf'"):
        resolve_checkpoint(config, "sf")


def test_script_args_in_serve_vllm_order() -> None:
    """serve_vllm.sh reads $1 model, $2 revision, $3 parser, $4 context length."""
    config = load_serve_config("qwen3-8b")
    _, ckpt = resolve_checkpoint(config, None)
    assert serve_script_args(config, ckpt) == ["Qwen/Qwen3-8B", "main", "qwen3", "32768", "0.9", "auto"]


def test_lora_script_args_and_served_names() -> None:
    """With adapters: base args, then repository, revision, rank and one name=path=sha256 per
    adapter; vLLM must list the base and "<base>+<adapter>" for each."""
    config = load_serve_config("qwen3-8b-organisms")
    assert config.lora is not None
    _, ckpt = resolve_checkpoint(config, None)
    args = serve_script_args(config, ckpt)
    assert args[:6] == ["Qwen/Qwen3-8B", "main", "qwen3", "32768", "0.9", "auto"]
    assert args[6:9] == ["Ankush7890/mas-risks-adapters", "main", "16"]
    specs = args[9:]
    assert len(specs) == 6 and all(len(spec.split("=")) == 3 for spec in specs)
    assert specs[0].startswith("discerning_s0_c100=8b/lora/discerning_s0/ckpt_100=89553b9c")
    names = expected_served_models(config, "qwen3-8b.main.b968826")
    assert names[0] == "qwen3-8b.main.b968826" and "qwen3-8b.main.b968826+naive_s2_c100" in names
    assert len(names) == 7


def test_organism_hashes_match_the_preregistration() -> None:
    """The serve config must serve exactly the adapters Ankush pre-registered for 8B."""
    import json

    registered = json.loads((REPO_ROOT / "docs/preregistration_8b_variants.json").read_text())
    config = load_serve_config("qwen3-8b-organisms")
    assert config.lora is not None
    for name, adapter in config.lora.adapters.items():
        entry = registered[name]
        assert entry["spec"] == f"lora:runs/{adapter.path}", (name, entry["spec"])
        assert entry["fingerprint"]["adapter_sha256"] == adapter.sha256, name


def test_served_name() -> None:
    assert expected_served_name("Qwen/Qwen3-8B", "main", QWEN3_8B_SHA) == "qwen3-8b.main.b968826"


def test_python_and_bash_derive_the_same_served_name() -> None:
    """Catches the two derivations drifting apart: runs serve_vllm.sh's SERVED_NAME line."""
    script = (REPO_ROOT / "scripts/vm/serve_vllm.sh").read_text().splitlines()
    (line,) = [x for x in script if x.startswith("SERVED_NAME=")]
    model, revision = "Qwen/Qwen3-4B-Instruct-2507", "main"
    bash = f'MODEL={model}; REVISION={revision}; SHA={QWEN3_8B_SHA}; {line}; echo "$SERVED_NAME"'
    out = subprocess.run(["bash", "-c", bash], check=True, capture_output=True, text=True).stdout
    assert out.strip() == expected_served_name(model, revision, QWEN3_8B_SHA)


def test_serve_script_refuses_to_start_without_a_key() -> None:
    """The endpoint is public: without VLLM_API_KEY the script must stop before vLLM starts."""
    env = {k: v for k, v in os.environ.items() if k != "VLLM_API_KEY"}
    done = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts/vm/serve_vllm.sh")], env=env, capture_output=True, text=True
    )
    assert done.returncode != 0
    assert "VLLM_API_KEY is not set" in done.stderr


def test_parse_serve_line() -> None:
    text = (
        "some earlier output\n"
        f"[serve_vllm] 2026-12-03T13:20:01+00:00 model=Qwen/Qwen3-8B revision=main "
        f"sha={QWEN3_8B_SHA} served_name=qwen3-8b.main.b968826 reasoning_parser=qwen3 "
        "max_model_len=32768 hf_token=no vllm=0.34.0\n"
    )
    assert parse_serve_line(text) == {
        "model": "Qwen/Qwen3-8B",
        "revision": "main",
        "sha": QWEN3_8B_SHA,
        "served_name": "qwen3-8b.main.b968826",
    }


def test_cache_tokens_and_suggested_concurrency() -> None:
    """vLLM's KV-cache line (format from the bluedot repo's A6000 start, 26-11-21)."""
    text = "INFO ... Maximum concurrency for 32,768 tokens per request: 3.55x\n"
    tokens = parse_cache_tokens(text)
    assert tokens == round(32768 * 3.55)
    n, how = suggest_concurrency(load_serve_config("qwen3-8b"), "24gb", tokens)
    assert n == tokens // 12000, how


def test_missing_cache_line_fails_loudly() -> None:
    with pytest.raises(AssertionError, match="Maximum concurrency"):
        parse_cache_tokens("vLLM log without the line")


def test_session_env_is_read_back_by_load_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the writer and the reader (risk_experiments.utils.load_env) drifting apart."""
    from risk_experiments import utils

    session = tmp_path / "serve_session.env"
    session.write_text(session_env_text("http://1.2.3.4:41234/v1", "k3y-_x", "qwen3-8b.main.b968826"))
    env = tmp_path / ".env"
    env.write_text("MISTRAL_API_KEY=unused\n")
    monkeypatch.setattr(utils, "ENV_PATH", env)
    monkeypatch.setattr(utils, "SESSION_ENV_PATH", session)
    for var in ("VLLM_BASE_URL", "VLLM_API_KEY", "VLLM_SERVED_MODEL", "MISTRAL_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    utils.load_env()
    assert os.environ["VLLM_BASE_URL"] == "http://1.2.3.4:41234/v1"
    assert os.environ["VLLM_API_KEY"] == "k3y-_x"
    assert os.environ["VLLM_SERVED_MODEL"] == "qwen3-8b.main.b968826"


def test_same_session_path_in_both_packages() -> None:
    from risk_experiments.utils import SESSION_ENV_PATH as read_from
    from vast_hosting.vast.common import SESSION_ENV_PATH as written_to

    assert read_from == written_to


def test_new_log_lines_shows_only_new_lines_and_last_progress_state() -> None:
    """Catches repeated output on every poll and progress bars printed state by state."""
    text = "first\nLoading 10%\rLoading 50%\rLoading 100%\n\nthird\nDownload 3%\rDownload 7%"
    lines, seen, progress = new_log_lines(text, 0)
    assert lines == ["first", "Loading 100%", "third"]
    assert (seen, progress) == (4, "Download 7%")
    lines, seen, progress = new_log_lines(text + "\rDownload 100%\nfourth\n", seen)
    assert lines == ["Download 100%", "fourth"] and (seen, progress) == (6, "")


def test_secret_profile_quotes_the_value() -> None:
    """The profile line must export exactly the secret, even with shell-special characters."""
    value = "hf_ab$c'd e"  # not a real token
    out = subprocess.run(
        ["bash", "-c", secret_profile("HF_TOKEN", value) + 'printf %s "$HF_TOKEN"'], capture_output=True, text=True
    )
    assert out.stdout == value


def test_hf_token_is_optional(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("MISTRAL_API_KEY=x\n")
    assert read_hf_token(env) is None
    env.write_text("HF_TOKEN=hf_fake\n")
    assert read_hf_token(env) == "hf_fake"
