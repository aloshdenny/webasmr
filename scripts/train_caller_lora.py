#!/usr/bin/env python3
"""LoRA fine-tune of the caller-line model (docs/DATASET_PLAN.md D3, 6.8 A) on a rented GPU.

Bases (picked with scripts/lcbench, 2026-12-17): Qwen/Qwen3.8-27B (top tier) and Qwen/Qwen3.5-9B (budget); the old
aoxo/gpt-oss-20b-uncensored path is kept (FlashAttention-3 kernel with attention-sink support, YaRN 131k).
Qwen3.5-architecture models load text-only (AutoModelForCausalLM -> Qwen3_5ForCausalLM); their Gated-DeltaNet layers
need flash-linear-attention for speed. LoRA goes on every linear layer of the language model.

- Data: prompt/completion conversational JSONL(.zst) from dataset/caller_corpus/build_sft.py; loss on completion only.
- YaRN RoPE config is left exactly as shipped (131k); after training the saved config is checked.
- Resumes from the newest checkpoint in --out (pods can disappear; the Mac syncs checkpoints to HF).

  python train_caller_lora.py --model Qwen/Qwen3.5-9B --data train.jsonl.zst --out out --max-len 16384 --max-minutes 90
"""
import argparse, glob, io, json, os, sys, time
import torch, zstandard
from datasets import Dataset



DEVICE = os.environ.get("T2A_DEVICE", "cuda")        # cpu only for the local smoke test


def load(path, limit=0):
    rows = []
    opener = (lambda p: io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8")) \
        if path.endswith(".zst") else (lambda p: open(p, encoding="utf-8"))
    for l in opener(path):
        if not l.strip(): continue
        r = json.loads(l); rows.append({"prompt": r["prompt"], "completion": r["completion"]})
        if limit and len(rows) >= limit: break
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="out")
    ap.add_argument("--max-len", type=int, default=32768); ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--save-steps", type=int, default=50); ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop cleanly (and save final) after this much training")
    a = ap.parse_args(); M = a.model; gptoss = "gpt-oss" in M
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer
    tok = AutoTokenizer.from_pretrained(M)
    if gptoss:
        model = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.bfloat16, use_cache=False, device_map="cuda",
                                                     attn_implementation="kernels-community/vllm-flash-attn3")
        rs = model.config.rope_scaling
        assert rs and rs.get("rope_type") == "yarn" and rs.get("factor") == 32.0, rs      # never train without YaRN
        n_layers = model.config.num_hidden_layers
        peft_cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules="all-linear",
                              target_parameters=[f"{i}.mlp.experts.gate_up_proj" for i in range(n_layers)] +
                                                [f"{i}.mlp.experts.down_proj" for i in range(n_layers)])
    else:
        # Qwen3.5-arch checkpoints are composite (vision + text); this loads the text model only, mapping
        # model.language_model.* -> model.* (checked on a tiny saved checkpoint). use_cache is not an init kwarg here.
        model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map=DEVICE, attn_implementation="sdpa")
        model.config.use_cache = False
        print("model class", type(model).__name__, flush=True)
        # every nn.Linear of the decoder (attention, Gated-DeltaNet projections, MLP); PEFT's all-linear skips lm_head
        peft_cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules="all-linear")
    # sanity: the weights really loaded (a wrong key mapping leaves random weights -> loss ~ ln(vocab) ~ 12)
    with torch.no_grad():
        ids = tok("The cat sat on the mat. It was a sunny day, and the children played outside in the park.",
                  return_tensors="pt").input_ids.to(model.device)
        l0 = model(input_ids=ids, labels=ids).loss.item()
    print(f"sanity loss {l0:.2f}", flush=True)
    if not os.environ.get("T2A_SKIP_SANITY"): assert l0 < 6, f"weights did not load (loss {l0:.2f})"   # skip: tiny random smoke model
    ds = load(a.data, a.limit)
    want = dict(output_dir=a.out, max_length=a.max_len, per_device_train_batch_size=1,
                gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine" if a.max_steps > 0 else "constant_with_warmup",
                warmup_ratio=0.03, num_train_epochs=1, max_steps=a.max_steps, bf16=True,
                gradient_checkpointing=True, logging_steps=5, save_steps=a.save_steps, save_total_limit=3,
                report_to="none", completion_only_loss=True, dataset_num_proc=8)
    t0 = time.time()
    import dataclasses, inspect
    known = {f.name for f in dataclasses.fields(SFTConfig)} | set(inspect.signature(SFTConfig.__init__).parameters)
    if "warmup_ratio" not in known:                      # renamed in newer TRL/transformers: express as steps
        want.pop("warmup_ratio"); want["warmup_steps"] = max(1, int(0.03 * (a.max_steps if a.max_steps > 0 else len(ds) / a.grad_accum)))
    dropped = sorted(k for k in want if k not in known)
    if dropped: print("SFTConfig: dropping unknown args", dropped, flush=True)
    cfg = SFTConfig(**{k: v for k, v in want.items() if k in known})
    class TimeLimit(TrainerCallback):                    # budget-bound runs: stop on time, then save "final"
        t = None
        def on_train_begin(self, args, state, control, **kw): self.t = time.time()
        def on_step_end(self, args, state, control, **kw):
            if a.max_minutes and time.time() - self.t > a.max_minutes * 60: control.should_training_stop = True
    tr = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg,
                    callbacks=[TimeLimit()])
    tr.model.print_trainable_parameters()
    ck = sorted(glob.glob(os.path.join(a.out, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    tr.train(resume_from_checkpoint=ck[-1] if ck else None)
    tr.save_model(os.path.join(a.out, "final"))
    toks = sum(len(x) for x in tr.train_dataset["input_ids"]) if "input_ids" in tr.train_dataset.column_names else None
    print(json.dumps({"secs": round(time.time() - t0), "steps": tr.state.global_step, "dataset_tokens": toks,
                      "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}), flush=True)
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__": main()
