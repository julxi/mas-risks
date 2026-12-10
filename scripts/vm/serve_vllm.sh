#!/usr/bin/env bash
# Start a vLLM server on a rented GPU, on the container's port 8000, which vast.ai publishes on
# the host's public IP (machine config open_ports). Clients on the laptop reach it directly at
# http://<ip>:<external port>/v1, no ssh tunnel.
# Usage (on the instance; uploaded and started by `mas-serve up`, src/vast_hosting/serve/cli.py):
#   bash serve_vllm.sh [model] [revision] [reasoning parser|none] [max model length]
#                      [gpu memory utilization] [kv cache dtype]
#                      [lora repo lora revision lora max rank name=path=sha256 ...]
#
# LoRA adapters (optional, serve config field `lora`): downloaded from the adapter repository
# (HF_TOKEN for a private one), each adapter_model.safetensors checked against its sha256 (the
# script stops on a mismatch), and served under "<served name>+<adapter name>" next to the base.
#
# The endpoint is public, so it must require a key: VLLM_API_KEY must be set (mas-serve installs
# it over ssh into /etc/profile.d/, which this script's login shell reads). vLLM reads the key
# from that variable itself, so it never appears on a command line or in `ps` (docs/CODING.md,
# secrets rule). vLLM then rejects /v1 requests without `Authorization: Bearer <key>`; mas-serve
# checks that it does.
#
# The served model name is derived from what is served, e.g. Qwen/Qwen3-8B at main (commit
# b968826...) -> qwen3-8b.main.b968826, so every run log that names the model also names the
# exact weights. Intentionally not passed by hand: a hand-typed name can disagree with what is
# served.
set -euo pipefail

: "${VLLM_API_KEY:?VLLM_API_KEY is not set: the public endpoint would be open to anyone}"

# vLLM and its Python packages live in this venv in the vastai/vllm image.
source /venv/main/bin/activate

MODEL="${1:-Qwen/Qwen3-4B-Instruct-2507}"
REVISION="${2:-main}"
# A model with a thinking part needs its parser (qwen3 for Qwen3-8B, deepseek_r1 for the 2507
# Thinking models), so the reasoning comes back separately from the answer; "none" otherwise.
REASONING_PARSER="${3:-none}"
# Context length (prompt + reply); vLLM refuses a length above the model's own.
MAX_MODEL_LEN="${4:-32768}"
# Share of GPU memory vLLM may take, and the KV-cache dtype (auto = model dtype; fp8 doubles the
# cache). Serve config fields gpu_memory_utilization and kv_cache_dtype (serve/config.py).
GPU_MEMORY_UTILIZATION="${5:-0.90}"
KV_CACHE_DTYPE="${6:-auto}"

# Branch names move; the commit hash records which weights were served.
SHA=$(python3 -c "import sys; from huggingface_hub import HfApi; print(HfApi().model_info(sys.argv[1], revision=sys.argv[2]).sha)" "$MODEL" "$REVISION")
SERVED_NAME="$(basename "$MODEL" | tr '[:upper:]' '[:lower:]').${REVISION}.${SHA:0:7}"
echo "[serve_vllm] $(date -Is) model=$MODEL revision=$REVISION sha=$SHA served_name=$SERVED_NAME reasoning_parser=$REASONING_PARSER max_model_len=$MAX_MODEL_LEN gpu_memory_utilization=$GPU_MEMORY_UTILIZATION kv_cache_dtype=$KV_CACHE_DTYPE hf_token=$([[ -n "${HF_TOKEN:-}" ]] && echo yes || echo no) vllm=$(vllm --version)"
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv

LORA_ARGS=()
if [[ $# -gt 6 ]]; then
  LORA_REPO="$7"
  LORA_REVISION="$8"
  LORA_MAX_RANK="$9"
  shift 9
  [[ $# -ge 1 ]] || { echo "[serve_vllm] LoRA repository given but no adapters" >&2; exit 1; }
  LORA_SHA=$(python3 -c "import sys; from huggingface_hub import HfApi; print(HfApi().model_info(sys.argv[1], revision=sys.argv[2]).sha)" "$LORA_REPO" "$LORA_REVISION")
  LORA_DIR="$HOME/lora/${LORA_REPO//\//_}/$LORA_SHA"
  # Only the listed adapter folders: the repository also holds other checkpoints and models.
  python3 - "$LORA_REPO" "$LORA_SHA" "$LORA_DIR" "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, sha, local, *specs = sys.argv[1:]
patterns = [spec.split("=")[1] + "/adapter_*" for spec in specs]
snapshot_download(repo, revision=sha, local_dir=local, allow_patterns=patterns)
EOF
  MODULES=()
  for spec in "$@"; do
    IFS='=' read -r NAME APATH WANT <<< "$spec"
    GOT=$(sha256sum "$LORA_DIR/$APATH/adapter_model.safetensors" | cut -d' ' -f1)
    if [[ "$GOT" != "$WANT" ]]; then
      echo "[serve_vllm] adapter $NAME ($APATH): sha256 $GOT, expected $WANT" >&2
      exit 1
    fi
    MODULES+=("$SERVED_NAME+$NAME=$LORA_DIR/$APATH")
  done
  echo "[serve_vllm] lora repo=$LORA_REPO revision=$LORA_REVISION sha=$LORA_SHA max_rank=$LORA_MAX_RANK adapters=${#MODULES[@]} (sha256 checked): ${MODULES[*]}"
  # --max-loras: all adapters in one batch, so panels mixing base and several adapters do not
  # make vLLM swap adapters in and out of the GPU.
  LORA_ARGS=(--enable-lora --max-lora-rank "$LORA_MAX_RANK" --max-loras "${#MODULES[@]}" --lora-modules "${MODULES[@]}")
fi

PARSER_ARGS=()
if [[ "$REASONING_PARSER" != "none" ]]; then
  PARSER_ARGS=(--reasoning-parser "$REASONING_PARSER")
fi

exec vllm serve "$MODEL" \
  --revision "$SHA" \
  --served-model-name "$SERVED_NAME" \
  --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --kv-cache-dtype "$KV_CACHE_DTYPE" \
  --seed 0 \
  "${PARSER_ARGS[@]}" \
  "${LORA_ARGS[@]}"
