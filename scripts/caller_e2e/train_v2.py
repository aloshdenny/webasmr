#!/usr/bin/env python3
"""v2 caller LoRA: train on the e2e slot task itself, from train-split calls (build_train_inputs.py).

The completion is 'N: text' for every slot, in order. Loss falls only on slots whose words we really know (echo / yes /
no lines from the transcript) and, if a fills file is given, on distilled lines for open slots; unknown slots without
a fill appear in context as 'N: ...' with no loss. Prompt = system + call (no-thinking chat template), never trained on.
Works on a pre-quantized bnb-NF4 directory (QLoRA, single 24 GB GPU) or a bf16 model (A100). Resumable.

  python train_v2.py --model D:/t2a/models/hemm15-nf4 --data train_inputs.jsonl --out runs/hemm15_v2 --max-len 6144
"""
import argparse, json, math, os, random, time
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, TrainerCallback)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def segments(row, fills):
    segs = []
    f = fills.get(row["id"], {})
    for k in sorted(row["refs"], key=int):
        v = row["refs"][k]
        if v.get("ref"): segs.append((f"{k}: {v['ref']}\n", True))
        elif f.get(k): segs.append((f"{k}: {f[k]}\n", True))
        else: segs.append((f"{k}: ...\n", False))
    return segs


class SlotData(Dataset):
    def __init__(self, path, tok, max_len, fills, limit=0, seed=0):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        random.Random(seed).shuffle(rows)
        self.items, skipped = [], 0
        eos = tok.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tok.get_vocab() else tok.eos_token_id
        for r in rows:
            try: p = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError: p = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
            ids = tok(p, add_special_tokens=False).input_ids; labels = [-100] * len(ids); ntr = 0
            for text, train in segments(r, fills):
                t = tok(text, add_special_tokens=False).input_ids
                ids += t; labels += (t if train else [-100] * len(t)); ntr += train
            ids.append(eos); labels.append(eos)
            if len(ids) > max_len or ntr == 0: skipped += 1; continue
            self.items.append((ids, labels))
            if limit and len(self.items) >= limit: break
        print(f"data: {len(self.items)} calls, skipped {skipped} (too long or nothing to learn), "
              f"{sum(sum(1 for x in l if x != -100) for _, l in self.items)} trained tokens", flush=True)

    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        ids, lab = self.items[i]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab)}


def collate(b):  # batch size 1: Gated-DeltaNet layers must never see padding
    assert len(b) == 1
    return {"input_ids": b[0]["input_ids"][None], "labels": b[0]["labels"][None]}


class TimeLimit(TrainerCallback):
    def __init__(self, minutes): self.m = minutes; self.t0 = None
    def on_train_begin(self, *a, **k): self.t0 = time.time()
    def on_step_end(self, args, state, control, **k):
        if self.m and time.time() - self.t0 > self.m * 60: control.should_save = True; control.should_training_stop = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fills"); ap.add_argument("--max-len", type=int, default=6144); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=16); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0); ap.add_argument("--save-steps", type=int, default=20)
    ap.add_argument("--quant", default="none", choices=["none", "nf4"], help="nf4 = quantize a bf16 repo on load (as q35-9b-nf4)")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    fills = {}
    if a.fills:
        for l in open(a.fills, encoding="utf-8"): r = json.loads(l); fills[r["id"]] = r["fills"]
    ds = SlotData(a.data, tok, a.max_len, fills, a.limit)
    kw = {}
    if a.quant == "nf4":  # same layout as the pre-quantized q35-9b-nf4: linear-attention in_proj_qkv/a/b, lm_head stay bf16
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.bfloat16,
                                                       llm_int8_skip_modules=["lm_head", "visual", "in_proj_a", "in_proj_b", "in_proj_qkv", "mtp"])
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", **kw)
    model.config.use_cache = False
    quant = getattr(model, "is_loaded_in_4bit", False) or getattr(model.config, "quantization_config", None) is not None
    if quant: model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                      gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules="all-linear",
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    args = TrainingArguments(output_dir=a.out, per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum,
                             num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=0.03,  # float = ratio (transformers 5.27 dropped warmup_ratio)
                            
                             logging_steps=1, save_steps=a.save_steps, save_total_limit=3, bf16=True,
                             gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                             optim="paged_adamw_8bit" if quant else "adamw_torch_fused", report_to=[],
                             dataloader_num_workers=0, remove_unused_columns=False, seed=0)
    tr = Trainer(model=model, args=args, train_dataset=ds, data_collator=collate, callbacks=[TimeLimit(a.max_minutes)])
    last = None
    if os.path.isdir(a.out):
        ck = [d for d in os.listdir(a.out) if d.startswith("checkpoint-")]
        if ck: last = os.path.join(a.out, max(ck, key=lambda d: int(d.split("-")[1])))
    t0 = time.time(); tr.train(resume_from_checkpoint=last)
    model.save_pretrained(os.path.join(a.out, "final")); tok.save_pretrained(os.path.join(a.out, "final"))
    print("TRAIN_DONE", json.dumps({"secs": round(time.time() - t0), "steps": tr.state.global_step,
                                    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)


if __name__ == "__main__": main()
