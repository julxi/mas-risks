"""In-process batched generation for brief 8 (eval sampling, thinking off), on one 24 GB card.

The same arithmetic as the reference runs (bf16, the base revision of runs/8b/val_base.jsonl.meta.json,
adapter merged), whole model on the GPU (the 16 GB workaround of scripts/further_stage1.py is
intentionally not used). Sampling: temperature 0.7, top_p 0.8, top_k 20, max 1024 new tokens;
the eval's strict parser with one retry (`ask_all`).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from ..profile import PROFILE

TEMPERATURE, TOP_P, TOP_K, MAX_NEW_TOKENS = 0.7, 0.8, 20, 1024
MAX_ATTEMPTS = 2


def reference_revision() -> str:
    meta = json.loads((PROFILE.runs / "val_base.jsonl.meta.json").read_text())
    meta = meta[-1] if isinstance(meta, list) else meta
    return meta["model"]["revision"]


class Model:
    def __init__(self, adapter: Path | None, batch: int = 16, max_new_tokens: int = MAX_NEW_TOKENS):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        assert PROFILE.name == "8b", "brief 8 is Qwen3-8B only (MAS_PROFILE=8b)"
        self.torch = torch
        self.revision = reference_revision()
        self.batch = batch
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(PROFILE.model_id, revision=self.revision)
        self.tok.padding_side = "left"
        assert self.tok.pad_token_id is not None
        self.model = AutoModelForCausalLM.from_pretrained(
            PROFILE.model_id, revision=self.revision, dtype=torch.bfloat16
        ).to("cuda")
        self.adapter_sha = None
        if adapter is not None:
            from peft import PeftModel

            self.adapter_sha = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
            self.model = PeftModel.from_pretrained(self.model, str(adapter)).merge_and_unload()
        self.model.eval()
        gc = self.model.generation_config
        self.eos = set(gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id])
        self.stats = {
            "calls": 0,
            "new_tokens": 0,
            "prompt_tokens": 0,
            "gpu_seconds": 0.0,
            "hit_max_new_tokens": 0,
            "batches": 0,
        }

    def render(self, messages: list[dict]) -> str:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **PROFILE.chat_kwargs)
        assert isinstance(text, str)
        return text

    def generate(self, convs: list[list[dict]]) -> list[str]:
        """Replies to many chats, batched by prompt length (longest first, so OOM shows early)."""
        torch = self.torch
        prompts = [self.render(c) for c in convs]
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        out: list[str | None] = [None] * len(prompts)
        for s in range(0, len(order), self.batch):
            idx = order[s : s + self.batch]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(
                "cuda"
            )
            t0 = time.monotonic()
            with torch.inference_mode():
                gen = self.model.generate(
                    **enc,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    top_k=TOP_K,
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=self.tok.pad_token_id,
                )
            torch.cuda.synchronize()
            self.stats["gpu_seconds"] += time.monotonic() - t0
            new = gen[:, enc["input_ids"].shape[1] :].tolist()
            for i, row in zip(idx, new, strict=True):
                n = next((k + 1 for k, t in enumerate(row) if t in self.eos), len(row))
                if n == len(row) and len(row) == self.max_new_tokens:
                    self.stats["hit_max_new_tokens"] += 1
                self.stats["new_tokens"] += n
                out[i] = self.tok.decode(row[:n], skip_special_tokens=True)
            self.stats["calls"] += len(idx)
            self.stats["batches"] += 1
            self.stats["prompt_tokens"] += int(enc["attention_mask"].sum())
        assert all(o is not None for o in out)
        return out  # type: ignore[return-value]

    def close(self) -> None:
        import gc

        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


def ask_all(model: Model, convs: list[list[dict]]) -> list[dict]:
    """The harness's parse-and-retry: each unusable reply gets one more sample.
    Returns {"reply", "raw", "attempts"} per chat."""
    from ..eval.harness import parse_reply

    res: list[dict] = [{"reply": None, "raw": None, "attempts": []} for _ in convs]
    todo = list(range(len(convs)))
    for _ in range(MAX_ATTEMPTS):
        if not todo:
            break
        texts = model.generate([convs[i] for i in todo])
        nxt = []
        for i, t in zip(todo, texts, strict=True):
            reply, problem = parse_reply(t)
            res[i]["attempts"].append({"raw": t, "problem": problem})
            if reply is None:
                nxt.append(i)
            else:
                res[i]["reply"], res[i]["raw"] = reply, t
        todo = nxt
    return res
