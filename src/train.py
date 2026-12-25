"""QLoRA fine-tuning on the first N receipts of a fixed shuffled order.

python -m src.train --n 200|800
Writes adapters/ft-N (not committed) and data/training_N.json.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from src.data import DATA_DIR, SEED, load_split, train_order
from src.vlm import BASE_MODEL, MAX_SIDE, load_model, load_processor, prompt_text, resize  # before other HF imports

from peft import LoraConfig, get_peft_model
from transformers import get_cosine_schedule_with_warmup

ADAPTERS = Path(__file__).resolve().parent.parent / "adapters"
LR = 2e-4
GRAD_ACCUM = 4
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])


def loss_on(model, processor, row, prompt):
    """Cross-entropy on the JSON answer only; the prompt and image are not scored."""
    answer = row["target"] + processor.tokenizer.eos_token
    batch = processor(text=[prompt + answer], images=[resize(row["image"])], return_tensors="pt").to(model.device)
    n = len(processor.tokenizer(answer, add_special_tokens=False)["input_ids"])
    # only the logits that predict the answer are computed, which saves GPU memory
    logits = model(**batch, use_cache=False, logits_to_keep=n + 1).logits[0, :-1]
    return torch.nn.functional.cross_entropy(logits.float(), batch["input_ids"][0, -n:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--fit-check", action="store_true", help="only train on the longest receipts, to check memory")
    args = ap.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.set_per_process_memory_fraction(1.0)  # fail instead of spilling into system RAM

    ds = load_split("train")
    processor = load_processor()
    model = load_model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    model.train()
    model.print_trainable_parameters()
    prompt = prompt_text(processor)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)

    lengths = [len(processor.tokenizer(t)["input_ids"]) for t in ds["target"]]
    order = train_order(len(ds))[: args.n]
    if args.fit_check:
        order = sorted(range(len(ds)), key=lambda i: -lengths[i])[:4]
        print("longest answers (tokens):", [lengths[i] for i in order], flush=True)

    updates = -(-len(order) // GRAD_ACCUM)
    sched = get_cosine_schedule_with_warmup(opt, max(1, updates // 10), updates)
    log, window = [], []
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step, i in enumerate(order, 1):
        loss = loss_on(model, processor, ds[i], prompt)
        (loss / GRAD_ACCUM).backward()
        window.append(loss.item())
        if step % GRAD_ACCUM == 0 or step == len(order):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if step % 20 == 0 or step == len(order):
            log.append({"receipts": step, "loss": round(sum(window) / len(window), 4)})
            window = []
            print(f"{step}/{len(order)} loss {log[-1]['loss']} {time.perf_counter() - start:.0f}s "
                  f"peak {torch.cuda.max_memory_reserved() / 2**30:.2f} GB", flush=True)

    record = {
        "base_model": BASE_MODEL,
        "method": "QLoRA (4-bit NF4)",
        "train_receipts": len(order),
        "epochs": 1,
        "optimizer_updates": updates,
        "batch_size": 1,
        "grad_accumulation": GRAD_ACCUM,
        "learning_rate": LR,
        "lora": LORA,
        "image_cap": f"{MAX_SIDE}x{MAX_SIDE} pixels (area)",
        "seed": SEED,
        "gpu": torch.cuda.get_device_name(0),
        "training_minutes": round((time.perf_counter() - start) / 60, 1),
        "peak_gpu_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_gpu_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "loss_log": log,
    }
    if args.fit_check:
        print(json.dumps({k: v for k, v in record.items() if "gb" in k or "minutes" in k}))
        return
    model.save_pretrained(str(ADAPTERS / f"ft-{args.n}"))
    (DATA_DIR / f"training_{args.n}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("saved", ADAPTERS / f"ft-{args.n}")


if __name__ == "__main__":
    main()
