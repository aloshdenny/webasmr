#!/usr/bin/env python3
"""v2 caller LoRA on the offloaded Qwen4-35B-A3B (q4_offload.py) on one 24 GB GPU. Same data and loss as train_v2.py.

Memory plan: dense weights bf16 on the GPU (frozen, LoRA on every nn.Linear except lm_head), routed experts streamed
from pinned RAM (fewer resident layers than for generation, to leave room for activations), gradient checkpointing per
decoder layer, and logits only at positions whose next token is trained (full 248k-vocab logits for a 6k-token call
would take ~6 GB). Resumable from the latest checkpoint; --max-minutes ends a burst cleanly.

  python train_q4.py --model D:/t2a/q4/Qwen4-35B-A3B-offload --data D:/t2a/caller_v2/train_inputs.jsonl --out D:/t2a/q4/runs/v2
"""
import argparse, json, os, sys, time
import torch, torch.nn.functional as F
from transformers import Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4_offload import load_q4
from train_v2 import SlotData, collate, TimeLimit


class SlotTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        ids, labels = inputs["input_ids"], inputs["labels"]
        tgt = labels[0, 1:]; pos = (tgt != -100).nonzero().squeeze(-1)          # predict token p+1 from position p
        out = model(input_ids=ids, logits_to_keep=pos, use_cache=False)
        logits = out.logits[0].float()                                            # [n_trained, vocab]
        loss = F.cross_entropy(logits, tgt[pos], reduction="sum")
        loss = loss / num_items_in_batch if num_items_in_batch else loss / max(1, pos.numel())
        return (loss, out) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fills"); ap.add_argument("--max-len", type=int, default=6144); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=16); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0); ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--resident", default="auto"); ap.add_argument("--headroom-gb", type=float, default=11.0)
    a = ap.parse_args()
    model, tok = load_q4(a.model, resident=a.resident if a.resident == "auto" else int(a.resident), headroom_gb=a.headroom_gb)
    fills = {}
    if a.fills:
        for l in open(a.fills, encoding="utf-8"): r = json.loads(l); fills[r["id"]] = r["fills"]
    ds = SlotData(a.data, tok, a.max_len, fills, a.limit)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # deprecated name, same behavior
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules="all-linear",
                                             exclude_modules=["lm_head"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    args = TrainingArguments(output_dir=a.out, per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum,
                             num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=0.03,  # float = ratio (transformers 5.27)
                            
                             logging_steps=1, save_steps=a.save_steps, save_total_limit=3, bf16=True,
                             optim="adamw_torch_fused", report_to=[], dataloader_num_workers=0,
                             remove_unused_columns=False, seed=0, average_tokens_across_devices=False)
    tr = SlotTrainer(model=model, args=args, train_dataset=ds, data_collator=collate, callbacks=[TimeLimit(a.max_minutes)])
    last = None
    if os.path.isdir(a.out):
        ck = [d for d in os.listdir(a.out) if d.startswith("checkpoint-")]
        if ck: last = os.path.join(a.out, max(ck, key=lambda d: int(d.split("-")[1])))
    t0 = time.time(); tr.train(resume_from_checkpoint=last)
    done = tr.state.global_step >= tr.state.max_steps
    model.save_pretrained(os.path.join(a.out, "final" if done else "latest"))
    print("TRAIN_DONE" if done else "TRAIN_BURST_END", json.dumps({"secs": round(time.time() - t0), "steps": tr.state.global_step,
          "max_steps": tr.state.max_steps, "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)


if __name__ == "__main__": main()
