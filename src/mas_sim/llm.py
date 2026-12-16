"""LLM calls over OpenAI-compatible chat-completions APIs, with a disk cache.

Models are named `provider:model_name`, e.g. `mistral:mistral-small-latest`,
`openai:gpt-4o`, `vllm:mistralai/Mistral-7B-Instruct-v0.3`. The provider table
maps each provider to a base URL and the environment variable holding its key.
This module never reads `.env`; the caller loads it into the environment.

Only `model`, `messages`, `temperature` and `max_tokens` are sent, plus
`reasoning_effort` and `enable_thinking` when the caller sets them. Other
provider-specific parameters (seeds, `response_format`, ...) are deliberately not used,
so a request means the same thing on every provider; output structure is enforced by our
own parser (mas_sim.output). The two exceptions exist because they change whether and
how much a reasoning model thinks; neither is sent when None:
- `reasoning_effort`: the provider decides which values it accepts (Mistral Large 4:
  low / medium / high; its default thinks at least as long as high).
- `enable_thinking`: vLLM only (sent as `chat_template_kwargs`, a vLLM extension that
  hybrid models' chat templates read, e.g. Qwen3-8B, which thinks unless it is False).
  Added 26-12-03 so Qwen3-8B can run without thinking, comparable to non-thinking models.

Reasoning ("thinking") models such as Mistral Large 4 return the message content as
a list of chunks instead of a string. `split_content` turns that into the reply text
(what the agent says, parsed and shown to others) and the reasoning text (logged
only, never shown to other agents). vLLM with a reasoning parser (Qwen3 thinking
models) instead returns the reasoning in a separate message field; `OpenAIBackend`
folds it into the same chunk format, so caching and splitting stay one code path.
"""

import asyncio
import hashlib
import itertools
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from openai import AsyncOpenAI


@dataclass(frozen=True)
class Provider:
    base_url: str | None  # fixed base URL; None = SDK default (OpenAI) or read from base_url_env
    key_env: str | None  # env var with the API key; None = local server without auth
    base_url_env: str | None = None  # env var with the base URL (local servers)


PROVIDERS: dict[str, Provider] = {
    "openai": Provider(base_url=None, key_env="OPENAI_API_KEY"),
    "mistral": Provider(base_url="https://api.mistral.ai/v1", key_env="MISTRAL_API_KEY"),
    # Hosted open-weight models (added 26-12-02 for Qwen3-4B-Instruct-2507, which OpenRouter
    # did not serve). Model names are full paths, e.g.
    # "fireworks:accounts/fireworks/models/qwen3-4b-instruct-2507".
    "fireworks": Provider(base_url="https://api.fireworks.ai/inference/v1", key_env="FIREWORKS_API_KEY"),
    # Self-hosted vLLM (src/vast_hosting, `mas-serve up`): a public endpoint that requires a key.
    # Both values come from serve_session.env, which risk_experiments.utils.load_env reads. A
    # local vLLM started without --api-key accepts any value, so set VLLM_API_KEY to anything.
    "vllm": Provider(base_url=None, key_env="VLLM_API_KEY", base_url_env="VLLM_BASE_URL"),
    "ollama": Provider(base_url=None, key_env=None, base_url_env="OLLAMA_BASE_URL"),
}


def split_model(model: str) -> tuple[str, str]:
    """'mistral:mistral-small-latest' -> ('mistral', 'mistral-small-latest')."""
    assert ":" in model, f"model must be 'provider:name', got {model!r}"
    provider, name = model.split(":", 1)
    assert provider in PROVIDERS, f"unknown provider {provider!r}; known: {sorted(PROVIDERS)}"
    assert name, f"empty model name in {model!r}"
    return provider, name


# --- message normalization -------------------------------------------------------
#
# Some chat templates (notably several Mistral instruct models served by vLLM or
# Ollama) reject two consecutive messages with the same role, and some older ones
# reject a system message. Normalization rewrites the message list so such models
# accept it. It changes the prompt, so the mode is part of the cache key and of the
# logged call record, and the logged messages are the normalized ones.

NORMALIZATIONS = ("none", "merge", "merge_fold_system")
MERGE_SEPARATOR = "\n\n"
_ROLES = ("system", "user", "assistant")


def validate_messages(messages: list[dict]) -> None:
    assert isinstance(messages, list) and messages, "messages must be a non-empty list"
    for i, m in enumerate(messages):
        assert set(m) == {"role", "content"}, f"message {i} has keys {sorted(m)}"
        assert m["role"] in _ROLES, f"message {i} has role {m['role']!r}"
        assert isinstance(m["content"], str) and m["content"].strip(), f"message {i} is empty"
        if m["role"] == "system":
            assert i == 0, f"system message at position {i}; only position 0 is allowed"


def normalize_messages(messages: list[dict], mode: str) -> list[dict]:
    """Return a new message list rewritten according to `mode`.

    none: unchanged.
    merge: consecutive messages with the same role are joined with MERGE_SEPARATOR.
    merge_fold_system: the system message is prepended to the first user message,
        then as `merge`.
    After merge modes, roles strictly alternate user/assistant (after an optional
    system message) and the first non-system message is a user message; otherwise
    AssertionError.
    """
    assert mode in NORMALIZATIONS, f"unknown normalization {mode!r}"
    validate_messages(messages)
    msgs = [dict(m) for m in messages]
    if mode == "none":
        return msgs
    if mode == "merge_fold_system" and msgs[0]["role"] == "system":
        system, rest = msgs[0], msgs[1:]
        assert rest and rest[0]["role"] == "user", "cannot fold system prompt: no user message follows it"
        rest[0] = {"role": "user", "content": system["content"] + MERGE_SEPARATOR + rest[0]["content"]}
        msgs = rest
    merged: list[dict] = []
    for m in msgs:
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1] = {"role": m["role"], "content": merged[-1]["content"] + MERGE_SEPARATOR + m["content"]}
        else:
            merged.append(m)
    body = merged[1:] if merged[0]["role"] == "system" else merged
    assert body and body[0]["role"] == "user", "first non-system message must be a user message"
    for a, b in itertools.pairwise(body):
        assert a["role"] != b["role"], "roles do not alternate after merging"
    return merged


# --- backends --------------------------------------------------------------------


class Backend(Protocol):
    async def chat(
        self,
        provider: str,
        model_name: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        reasoning_effort: str | None = None,
        enable_thinking: bool | None = None,
    ) -> tuple[str | list, str]:
        """Return (message content, finish_reason). Content is a string, or a list of
        chunks for reasoning models (see split_content)."""
        ...


def split_content(content: object, model: str, finish_reason: str) -> tuple[str, str | None]:
    """Message content -> (reply text, reasoning text or None).

    A string is the reply itself. A list is Mistral's chunk format for reasoning models
    (verified on mistral-large-4-0, 26-12-02):
        [{"type": "thinking", "thinking": [{"type": "text", "text": ...}, ...], "closed": true},
         {"type": "text", "text": ...}]
    Strict on purpose: an unknown chunk type, an unclosed thinking block (the model ran
    out of tokens while thinking) or a reply without any text chunk raises, so a
    half-finished reply is never cached or parsed as if it were complete.
    """
    if isinstance(content, str):
        return content, None
    where = f"{model} (finish_reason={finish_reason})"
    if not isinstance(content, list):
        raise TypeError(f"{where} returned {type(content).__name__} content, neither str nor a chunk list")
    texts: list[str] = []
    thoughts: list[str] = []
    for i, chunk in enumerate(content):
        if not isinstance(chunk, dict) or "type" not in chunk:
            raise TypeError(f"{where}: content chunk {i} is not a typed dict: {chunk!r}")
        if chunk["type"] == "text":
            assert isinstance(chunk["text"], str), f"{where}: chunk {i} text is {type(chunk['text'])}"
            texts.append(chunk["text"])
        elif chunk["type"] == "thinking":
            if chunk["closed"] is not True:
                raise ValueError(f"{where}: thinking block {i} was not closed (ran out of tokens while thinking?)")
            for j, part in enumerate(chunk["thinking"]):
                assert part["type"] == "text", f"{where}: thinking part {i}.{j} has type {part['type']!r}"
                thoughts.append(part["text"])
        else:
            raise TypeError(f"{where}: unknown content chunk type {chunk['type']!r}")
    if not texts:
        raise ValueError(f"{where}: reply has no text chunk (only reasoning)")
    return "".join(texts), "\n\n".join(thoughts) if thoughts else None


class OpenAIBackend:
    """Real API calls via the `openai` SDK (which retries transient errors itself)."""

    # timeout_s is per attempt and deliberately generous (was 120 s until 26-12-04): a
    # thinking model's reply of up to 16k tokens on a shared self-hosted GPU decodes at
    # roughly 10-20 tok/s per request under load, i.e. up to ~25 min. A timed-out call is
    # abandoned and re-sent, wasting its work. Measured: convos/julian/26-12-04_vllm_throughput_LOG.md.
    def __init__(self, max_retries: int = 6, timeout_s: float = 1800.0) -> None:
        self._clients: dict[str, AsyncOpenAI] = {}
        self._max_retries = max_retries
        self._timeout_s = timeout_s

    def _client(self, provider: str) -> AsyncOpenAI:
        if provider not in self._clients:
            from openai import AsyncOpenAI

            p = PROVIDERS[provider]
            if p.key_env is not None:
                assert os.environ.get(p.key_env), (
                    f"environment variable {p.key_env} is not set (needed for provider {provider!r}); "
                    "put it into the repo's .env"
                )
                api_key = os.environ[p.key_env]
            else:
                # Local servers ignore the key, but the SDK refuses an empty one.
                api_key = "unused-local"
            base_url = p.base_url
            if p.base_url_env is not None:
                assert os.environ.get(p.base_url_env), (
                    f"environment variable {p.base_url_env} is not set (needed for provider {provider!r})"
                )
                base_url = os.environ[p.base_url_env]
            self._clients[provider] = AsyncOpenAI(
                api_key=api_key, base_url=base_url, max_retries=self._max_retries, timeout=self._timeout_s
            )
        return self._clients[provider]

    async def chat(
        self, provider, model_name, messages, temperature, max_tokens, reasoning_effort=None, enable_thinking=None
    ):
        client = self._client(provider)
        # max_tokens, not max_completion_tokens: Mistral and local OpenAI-compatible
        # servers accept max_tokens; OpenAI reasoning models would need the other one.
        extra: dict = {} if reasoning_effort is None else {"reasoning_effort": reasoning_effort}
        if enable_thinking is not None:
            assert provider == "vllm", f"enable_thinking is a vLLM chat-template parameter, not for {provider!r}"
            extra["extra_body"] = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        resp = await client.chat.completions.create(
            model=model_name, messages=messages, temperature=temperature, max_tokens=max_tokens, **extra
        )
        assert len(resp.choices) == 1, f"expected 1 choice, got {len(resp.choices)}"
        choice = resp.choices[0]
        text = choice.message.content
        if text is None:
            raise NoTextError(
                f"{provider}:{model_name} returned no text (finish_reason={choice.finish_reason})",
                vllm_reasoning(choice.message.model_extra, f"{provider}:{model_name}"),
            )
        reasoning = vllm_reasoning(choice.message.model_extra, f"{provider}:{model_name}")
        # A chat template that ignores the switch would think anyway, silently changing the condition.
        assert not (enable_thinking is False and reasoning), (
            f"{provider}:{model_name} returned reasoning although enable_thinking=False"
        )
        if reasoning is not None:
            assert isinstance(text, str), f"{provider}:{model_name}: reasoning field next to non-string content"
            # Mistral's chunk format (see split_content). "closed": vLLM returns content only
            # after the reasoning block ended; a reply cut off while thinking has no content
            # and failed above.
            thinking = {"type": "thinking", "thinking": [{"type": "text", "text": reasoning}], "closed": True}
            return [thinking, {"type": "text", "text": text}], str(choice.finish_reason)
        # The SDK types content as str, but leaves Mistral's chunk lists (reasoning
        # models) as plain Python lists; split_content handles both.
        return text, str(choice.finish_reason)


class NoTextError(RuntimeError):
    """A reply without content. `reasoning` holds the reasoning text the server sent, if any."""

    def __init__(self, message: str, reasoning: str | None) -> None:
        super().__init__(message)
        self.reasoning = reasoning


# vLLM's name for the separate reasoning field of a chat message: `reasoning` in vLLM 0.34
# (image vastai/vllm:v0.34.0, Qwen3-8B, seen 26-12-03); `reasoning_content` in older versions
# [from memory], read too so an image change cannot drop the reasoning silently.
VLLM_REASONING_FIELDS = ("reasoning_content", "reasoning")


def vllm_reasoning(extra: dict | None, where: str) -> str | None:
    """The reasoning text of a vLLM reply, from the message's non-standard fields; None if absent.

    Fails if both field names carry different texts: then it is unclear which one is the
    reasoning, and silently picking one could log the wrong text.
    """
    found = {k: extra[k] for k in VLLM_REASONING_FIELDS if extra and extra.get(k)}
    if not found:
        return None
    values = set(found.values())
    assert len(values) == 1, f"{where}: different texts in reasoning fields {sorted(found)}"
    value = values.pop()
    assert isinstance(value, str), f"{where}: reasoning field is {type(value).__name__}, not str"
    return value


# --- client with cache -----------------------------------------------------------


@dataclass(frozen=True)
class Completion:
    text: str
    sent_messages: list[dict]  # after normalization: exactly what the API received
    finish_reason: str
    cache_hit: bool
    reasoning: str | None = None  # reasoning models only; never shown to other agents


class LLMClient:
    """Cached, concurrency-limited access to chat models.

    Cache key: (model, normalization, normalized messages, temperature, max_tokens,
    replicate, reasoning_effort if set, enable_thinking if set). `replicate` is part of the
    key so that repeated runs of the same condition get independent samples, while
    re-running the same replicate (resuming a sweep, re-analysis) returns the stored reply. One JSON file per entry.
    """

    def __init__(self, cache_dir: Path | None, backend: Backend | None = None, max_concurrency: int = 8) -> None:
        self.cache_dir = cache_dir
        self.backend = backend if backend is not None else OpenAIBackend()
        self._sem = asyncio.Semaphore(max_concurrency)
        self.n_api_calls = 0
        self.n_cache_hits = 0

    async def complete(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        replicate: int,
        normalization: str = "none",
        reasoning_effort: str | None = None,
        enable_thinking: bool | None = None,
    ) -> Completion:
        provider, name = split_model(model)
        assert 0.0 <= temperature <= 2.0, temperature
        assert max_tokens > 0, max_tokens
        sent = normalize_messages(messages, normalization)
        assert reasoning_effort is None or (isinstance(reasoning_effort, str) and reasoning_effort), reasoning_effort
        assert enable_thinking is None or isinstance(enable_thinking, bool), enable_thinking
        key_obj = {
            "model": model,
            "normalization": normalization,
            "messages": sent,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "replicate": replicate,
        }
        # Only in the key when set, so cache entries written before the parameter
        # existed (26-12-02) keep their keys.
        if reasoning_effort is not None:
            key_obj["reasoning_effort"] = reasoning_effort
        if enable_thinking is not None:
            key_obj["enable_thinking"] = enable_thinking
        key = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / key[:2] / f"{key}.json" if self.cache_dir is not None else None
        if path is not None and path.exists():
            entry = json.loads(path.read_text())
            assert entry["request"] == key_obj, f"cache entry {path} does not match its key"
            self.n_cache_hits += 1
            # Entries written before reasoning support (before 26-12-02) have no
            # "reasoning" key; they all come from non-reasoning models.
            reasoning = entry.get("reasoning")
            return Completion(entry["text"], sent, entry["finish_reason"], cache_hit=True, reasoning=reasoning)
        async with self._sem:
            content, finish_reason = await self.backend.chat(
                provider,
                name,
                sent,
                temperature,
                max_tokens,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
            )
        # Split before the cache write, so a malformed or unfinished reply is never
        # stored and replayed.
        text, reasoning = split_content(content, model, finish_reason)
        self.n_api_calls += 1
        if path is not None:
            _atomic_write_json(
                path, {"request": key_obj, "text": text, "reasoning": reasoning, "finish_reason": finish_reason}
            )
        return Completion(text, sent, finish_reason, cache_hit=False, reasoning=reasoning)


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as f:
        json.dump(obj, f)
        tmp = Path(f.name)
    tmp.replace(path)
