"""Brief 8: back up the v2 adapter checkpoints to the private repo Ankush7890/mas-risks-adapters
under 8b_v2/lora/<name>/ckpt_<q>/ (LOG sections 44, 46: the first seed-0 adapters were lost
because the upload was blocked).

    uv run python scripts/upload_v2_adapters.py

Uses HF_TOKEN_WRITE from .env (HF_TOKEN there is read-only). Uploads every finished checkpoint
under runs/8b_v2/lora/ whose adapter_model.safetensors is not on the repo yet or differs from it
(sha256); a checkpoint written in the last 2 minutes is left for the next run. Prints one line per
checkpoint with its sha256.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parents[1]
LORA = REPO / "runs" / "8b_v2" / "lora"
HF_REPO = "Ankush7890/mas-risks-adapters"
FILES = ("adapter_model.safetensors", "adapter_config.json", "README.md")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    token = dotenv_values(REPO / ".env").get("HF_TOKEN_WRITE")
    assert token, "HF_TOKEN_WRITE missing from .env"
    api = HfApi(token=token)
    remote = {
        f.path: getattr(f.lfs, "sha256", None)
        for f in api.list_repo_tree(HF_REPO, path_in_repo="8b_v2", recursive=True)
        if hasattr(f, "lfs")
    } if any(e.path == "8b_v2" for e in api.list_repo_tree(HF_REPO)) else {}
    for ckpt in sorted(LORA.glob("*/ckpt_*")):
        weights = ckpt / "adapter_model.safetensors"
        if not all((ckpt / f).exists() for f in FILES) or time.time() - weights.stat().st_mtime < 120:
            print(f"{ckpt.relative_to(LORA)}: not finished, skipped")
            continue
        digest = sha256(weights)
        dest = f"8b_v2/lora/{ckpt.relative_to(LORA)}"
        if remote.get(f"{dest}/adapter_model.safetensors") == digest:
            print(f"{ckpt.relative_to(LORA)}: on the repo already, sha256 {digest}")
            continue
        api.upload_folder(repo_id=HF_REPO, folder_path=ckpt, path_in_repo=dest,
                          allow_patterns=list(FILES), commit_message=f"brief 8: {dest}")
        print(f"{ckpt.relative_to(LORA)}: uploaded, sha256 {digest}")


if __name__ == "__main__":
    main()
