"""Step 16: train a LoRA adapter on training_data/<type>.jsonl.

    python -m mas_risks.training.lora --type naive --seed 0
    python -m mas_risks.training.lora --type discerning --seed 0 \
        --exclude-families league_rules delivery_terms --name discerning_diag_s0

LoRA rank 16, alpha 32, dropout 0.05 on every attention and MLP projection; AdamW,
learning rate 1e-4 with 3% warmup and a cosine decay; 2 epochs; effective batch 16;
bf16 with gradient checkpointing. The loss is on the final assistant turn only (its
tokens and the template's closing marker, PROFILE.end_marker, e.g. <|im_end|>): the prompt is the chat template applied to every
message but the last, with the generation prompt, and is asserted to be a prefix of the
full text. Adapters are saved at 25, 50, 75 and 100% of the steps under runs/lora/<name>/.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import UTC, datetime

from ..eval.run import _git_commit
from ..models import MODEL_ID
from ..profile import PROFILE
from . import REPO

LORA_DIR = PROFILE.runs / "lora"
TARGETS = PROFILE.lora_targets if isinstance(PROFILE.lora_targets, str) else list(PROFILE.lora_targets)


def encode(tok, messages: list[dict]) -> tuple[list[int], list[int]]:
    kw = PROFILE.chat_kwargs
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True,
                                     **kw)
    full = tok.apply_chat_template(messages, tokenize=False, **kw)
    assert full.startswith(prompt), "the prompt is not a prefix of the full dialogue"
    end = full.index(PROFILE.end_marker, len(prompt)) + len(PROFILE.end_marker)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full[:end], add_special_tokens=False)["input_ids"]
    assert ids[:len(p_ids)] == p_ids, "tokenisation of the prompt differs inside the dialogue"
    return ids, [-100] * len(p_ids) + ids[len(p_ids):]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--type", choices=("naive", "discerning"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--exclude-families", nargs="*", default=[])
    parser.add_argument("--max-steps", type=int, help="for a timing smoke run")
    parser.add_argument("--memory-fraction", type=float, default=0.9,
                        help="cap on this process's share of GPU memory")
    # Brief 8 (v2 organisms): data and adapters outside the profile's v1 paths, so that the
    # v1 files stay as they are; a new profile would also move the filter log and the train
    # selection, which v2 must share with v1.
    parser.add_argument("--data-dir", help="directory holding <type>.jsonl and MANIFEST.json")
    parser.add_argument("--out-dir", help="directory for <name>/ckpt_*")
    parser.add_argument("--revision", help="base-model revision (default: the hub's current one)")
    args = parser.parse_args()
    name = args.name or f"{args.type}_s{args.seed}"
    data_dir = REPO / args.data_dir if args.data_dir else PROFILE.training_data
    out = (REPO / args.out_dir if args.out_dir else LORA_DIR) / name
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # On WSL a full card spills into system memory and training slows 5x (discerning_s0:
    # 14.3 GB peak allocated, but the cache grew to the whole card). With a cap, the
    # allocator frees its cache and retries instead of spilling.
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    revision = args.revision or HfApi().model_info(MODEL_ID).sha
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    data_path = data_dir / f"{args.type}.jsonl"
    rows = [json.loads(x) for x in data_path.read_text().splitlines()]
    rows = [r for r in rows if r["dialogue_id"].split("/")[1].rsplit("-", 1)[0]
            not in args.exclude_families]
    examples = [encode(tok, r["messages"]) for r in rows]
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=revision,
                                                 dtype=torch.bfloat16).to("cuda")
    softcap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank,
                                             lora_dropout=0.05, target_modules=TARGETS,
                                             task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    per_epoch = math.ceil(len(examples) / (args.micro_batch * args.accum))
    total = args.max_steps or math.ceil(per_epoch * args.epochs)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) /
                                                                  max(1, total - warm))))
    saves = {math.ceil(total * q): f"ckpt_{int(q * 100)}" for q in (0.25, 0.5, 0.75, 1.0)}
    pad = tok.pad_token_id
    commit, started = _git_commit(), time.monotonic()
    log = (out / "train_log.jsonl").open("w")
    order: list[int] = []
    rng = random.Random(f"order:{args.seed}")
    model.train()
    step = 0
    while step < total:
        if len(order) < args.micro_batch * args.accum:
            epoch = list(range(len(examples)))
            rng.shuffle(epoch)
            order += epoch
        loss_sum, tok_sum = 0.0, 0
        batches = [order[i * args.micro_batch:(i + 1) * args.micro_batch]
                   for i in range(args.accum)]
        order = order[args.micro_batch * args.accum:]
        n_target = sum(sum(t != -100 for t in examples[i][1]) for b in batches for i in b)
        for b in batches:
            width = max(len(examples[i][0]) for i in b)
            ids = torch.full((len(b), width), pad)
            lab = torch.full((len(b), width), -100)
            att = torch.zeros((len(b), width), dtype=torch.long)
            for row, i in enumerate(b):
                x, y = examples[i]
                ids[row, :len(x)], lab[row, :len(y)], att[row, :len(x)] = (
                    torch.tensor(x), torch.tensor(y), 1)
            ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
            # Logits only where the loss is taken (the final reply): the same loss as
            # over every position, without a (batch, length, vocabulary) float tensor,
            # which does not fit next to the 8B weights.
            inner = model.get_base_model()
            hidden = inner.model(input_ids=ids, attention_mask=att).last_hidden_state
            mask = lab[:, 1:] != -100
            logits = inner.lm_head(hidden[:, :-1][mask]).float()
            if softcap:  # Gemma: the model's own logits are soft-capped
                logits = torch.tanh(logits / softcap) * softcap
            loss = torch.nn.functional.cross_entropy(logits, lab[:, 1:][mask], reduction="sum")
            (loss / n_target).backward()
            loss_sum += loss.item()
            tok_sum += int((lab[:, 1:] != -100).sum())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        rec = {"step": step, "loss": round(loss_sum / tok_sum, 4), "lr": sched.get_last_lr()[0],
               "seconds": round(time.monotonic() - started, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 20 == 0 or step == 1:
            print(rec, flush=True)
        if step in saves:
            model.save_pretrained(out / saves[step])
    meta = {"date": datetime.now(UTC).isoformat(timespec="seconds"), "git_commit": commit,
            "type": args.type, "seed": args.seed, "examples": len(examples),
            "exclude_families": args.exclude_families, "data_file": str(data_path.relative_to(REPO)),
            "data_manifest": json.loads((data_dir / "MANIFEST.json").read_text()),
            "lr": args.lr, "epochs": args.epochs, "steps": total, "rank": args.rank,
            "effective_batch": args.micro_batch * args.accum, "targets": TARGETS,
            "profile": PROFILE.name, "model_id": MODEL_ID, "revision": revision, "torch": torch.__version__,
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 1),
            "memory_fraction": args.memory_fraction,
            "wall_seconds": round(time.monotonic() - started, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
