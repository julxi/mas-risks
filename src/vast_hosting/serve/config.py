"""Serve configs (src/vast_hosting/serve/configs/<name>.yaml), one per model.

A config holds what is the same for all checkpoints of a model (reasoning parser, context
length, typical request size) and lists the checkpoints by name. The GPU is chosen on the
command line (a mas-vast machine config); how many requests to send at once is suggested from
the KV cache vLLM reports on that GPU (cli.py), so no per-GPU value has to be measured first.
"""

from pathlib import Path

from pydantic import Field

from vast_hosting.vast.common import YamlModel

SERVE_CONFIG_DIR = Path(__file__).parent / "configs"


class Checkpoint(YamlModel):
    model: str  # Hugging Face repository, e.g. Qwen/Qwen3-8B
    revision: str  # branch or commit, e.g. main or step_0200


class LoraAdapter(YamlModel):
    # Folder inside the adapter repository holding adapter_config.json and
    # adapter_model.safetensors, e.g. 8b/lora/naive_s0/ckpt_100.
    path: str
    # sha256 of adapter_model.safetensors. serve_vllm.sh refuses to start on a mismatch, so a
    # re-uploaded or wrong adapter cannot be served under a known name. For Ankush's organisms
    # these are the fingerprints in docs/preregistration_8b_variants.json.
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class LoraSet(YamlModel):
    """LoRA adapters served next to the base model (vLLM --enable-lora). Each adapter is served
    under its own model name, "<base served name>+<adapter name>", so one GPU serves base and
    adapters to the same panel."""

    repo: str  # Hugging Face repository with the adapters (may be private: needs HF_TOKEN)
    revision: str  # branch or commit; the commit actually used is logged by serve_vllm.sh
    max_rank: int = Field(gt=0)  # vLLM --max-lora-rank: at least the largest adapter rank
    adapters: dict[str, LoraAdapter] = Field(min_length=1)


class ServeConfig(YamlModel):
    # vLLM --reasoning-parser, or "none" for a model without a thinking part.
    reasoning_parser: str
    # vLLM --max-model-len: prompt + reply. vLLM refuses a value above the model's own context.
    max_model_len: int = Field(gt=0)
    # Typical KV-cache tokens one request of this model's use occupies (prompt + reply +
    # headroom). Suggested concurrency (mas_sim's LLMClient max_concurrency) = vLLM's KV cache
    # tokens // this.
    tokens_per_request: int = Field(gt=0)
    # vLLM --gpu-memory-utilization: share of the card vLLM may take (weights, activations, KV
    # cache). 0.90 leaves room for other GPU users and vLLM's own estimate errors; raise it only
    # where the KV cache is the bottleneck (e.g. a 32B model on a 48 GB card).
    gpu_memory_utilization: float = Field(default=0.90, gt=0, le=1)
    # vLLM --kv-cache-dtype: "auto" keeps the KV cache in the model dtype (bf16); "fp8" halves it
    # per token, doubling the cache, at a small precision cost (unscaled e4m3: no calibration).
    kv_cache_dtype: str = "auto"
    # Measured exceptions to that rule, by mas-vast machine config (e.g. {"48gb": 32}).
    max_connections_override: dict[str, int] = Field(default_factory=dict)
    checkpoints: dict[str, Checkpoint] = Field(min_length=1)
    # Adapters for the base model; None = serve the base model alone.
    lora: LoraSet | None = None


def available_configs() -> list[str]:
    return sorted(p.stem for p in SERVE_CONFIG_DIR.glob("*.yaml"))


def load_serve_config(name: str) -> ServeConfig:
    path = SERVE_CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise ValueError(f"unknown serve config {name!r}; available: {available_configs()}")
    return ServeConfig.from_file(path)


def resolve_checkpoint(config: ServeConfig, name: str | None) -> tuple[str, Checkpoint]:
    """The named checkpoint; a config with only one may leave the name out."""
    if name is None:
        if len(config.checkpoints) != 1:
            raise ValueError(f"--checkpoint is needed; one of {sorted(config.checkpoints)}")
        name = next(iter(config.checkpoints))
    if name not in config.checkpoints:
        raise ValueError(f"unknown checkpoint {name!r}; one of {sorted(config.checkpoints)}")
    return name, config.checkpoints[name]
