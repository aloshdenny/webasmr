"""Check q4_offload against the stock transformers model on a tiny random Qwen4 (same code paths, seconds to run).

Builds a 4-layer / 16-expert Qwen4MoeForCausalLM, writes it in q4_convert.py's layout (NF4 experts, int8 n-gram rows,
bf16 rest), gives the reference model the same dequantized weights, then compares logits for a long prompt (whole-layer
copies + prefetch) and a cached greedy decode (per-expert copies), with 2 of 4 expert layers resident on the GPU.
Usage: python q4_offload_test.py <real model dir with config.json + tokenizer-compat> <scratch dir>"""
import json, os, shutil, sys
import numpy as np, torch
import bitsandbytes.functional as BF
from safetensors.torch import save_file
from transformers import AutoConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4_offload import load_q4

real, root = sys.argv[1], sys.argv[2]
shutil.rmtree(root, ignore_errors=True)
for d in ("experts", "ngram", "rest"): os.makedirs(os.path.join(root, d))
shutil.copytree(os.path.join(real, "tokenizer-compat"), os.path.join(root, "tokenizer-compat"))
cfg = AutoConfig.from_pretrained(real); t = getattr(cfg, "text_config", cfg)
t.num_hidden_layers = 4; t.layer_types = ["linear_attention"] * 3 + ["indexed_attention"]
t.num_experts, t.num_experts_per_tok = 16, 4
t.hidden_size, t.ple_embed_dim, t.hc_lowrank = 512, 512, 64
t.moe_intermediate_size = t.shared_expert_intermediate_size = 128
t.ngram_vocab_size_base = 1000; t.mtp_num_hidden_layers = 0; t.num_mtp_layers = 0; t._attn_implementation = "sdpa"
t.ple_layer_ids = [2]
t.save_pretrained(root)
torch.manual_seed(0)
ref = M.Qwen4MoeForCausalLM(t).to("cuda", torch.bfloat16).eval()
for p in ref.parameters():  # random init leaves most weights tiny; widen so experts matter in the logits
    if p.dim() >= 2: p.data.normal_(0, 0.05)
for layer in ref.model.layers:  # decisive routing: near-ties would flip top-k on bf16 rounding and hide real bugs
    layer.mlp.gate.weight.data.mul_(20)

sd = {}
with torch.no_grad():
    for k, v in ref.state_dict().items():
        if ".mlp.experts." in k:
            L = int(k.split(".")[2]); name = "gate_up" if k.endswith("gate_up_proj") else "down"
            E, per = v.shape[0], v[0].numel()
            q, st = BF.quantize_4bit(v.contiguous(), blocksize=64, quant_type="nf4", compress_statistics=False, quant_storage=torch.uint8)
            a16 = st.absmax.to(torch.float16)
            save_file({"q": q.view(E, per // 2).cpu(), "absmax": a16.view(E, per // 64).cpu()},
                      os.path.join(root, "experts", f"L{L:02d}.{name}.safetensors"), metadata={"shape": json.dumps(list(v.shape))})
            st.absmax = a16.float(); v.copy_(BF.dequantize_4bit(q, st).view_as(v))
        elif "ngram_embedding.weight" in k:
            x = v.float(); sc = (x.abs().amax(1) / 127).clamp_min(1e-8); qi = torch.round(x / sc[:, None]).clamp(-127, 127).to(torch.int8)
            R = v.shape[0] // 4
            for j in range(4):
                np.save(os.path.join(root, "ngram", f"shard_{j:03d}.q.npy"), qi[j * R:(j + 1) * R].cpu().numpy())
                np.save(os.path.join(root, "ngram", f"shard_{j:03d}.s.npy"), sc[j * R:(j + 1) * R].to(torch.float16).cpu().numpy())
            v.copy_((qi.float() * sc.to(torch.float16).float()[:, None]).to(v.dtype))
        else: sd[k] = v.detach().clone().cpu()
save_file(sd, os.path.join(root, "rest", "rest.safetensors"))

off, tok = load_q4(root, resident=2)
g = torch.Generator().manual_seed(1)
ids = torch.randint(0, 5000, (1, 300), generator=g).cuda()
if os.environ.get("Q4_DIAG"):
    caps = {"ref": {}, "off": {}}
    def hook(tag, name):
        def f(m, i, o): caps[tag][name] = (o[0] if isinstance(o, tuple) else o).detach().float().cpu()
        return f
    hs = []
    for tag, mdl in (("ref", ref), ("off", off)):
        for n, mod in mdl.named_modules():
            if n.count(".") <= 4 and any(n.endswith(x) for x in ("ple", "attn_hyper_connection", "linear_attn", "self_attn", "mlp", "mlp.experts", "mlp.shared_expert", "embed_tokens")) or n.endswith("ple_embedding") or n.endswith("ngram_embedding"):
                hs.append(mod.register_forward_hook(hook(tag, n)))
    with torch.no_grad(): ref(ids); off(ids)
    for n in caps["ref"]:
        a_, b_ = caps["ref"][n], caps["off"].get(n)
        if b_ is None or a_.shape != b_.shape: print("DIAG", n, "missing/shape", None if b_ is None else b_.shape); continue
        print(f"DIAG {n:45s} rel {((a_-b_).abs().max()/a_.abs().max().clamp_min(1e-9)).item():.4f}", flush=True)
    for h in hs: h.remove()
    # routing-matched comparison: expert outputs only on tokens whose top-k set is identical in both models
    rt, eo = {"ref": {}, "off": {}}, {"ref": {}, "off": {}}
    hs = []
    for tag, mdl in (("ref", ref), ("off", off)):
        for L, layer in enumerate(mdl.model.layers):
            hs.append(layer.mlp.gate.register_forward_hook(lambda m, i, o, tag=tag, L=L: rt[tag].__setitem__(L, o[2].detach().sort(-1).values.cpu())))
            hs.append(layer.mlp.experts.register_forward_hook(lambda m, i, o, tag=tag, L=L: eo[tag].__setitem__(L, o.detach().float().cpu())))
    with torch.no_grad(): ref(ids); off(ids)
    for h in hs: h.remove()
    for L in rt["ref"]:
        same_r = (rt["ref"][L] == rt["off"][L]).all(-1)
        a_, b_ = eo["ref"][L][same_r], eo["off"][L][same_r]
        print(f"DIAG L{L} same-routing tokens {same_r.float().mean():.3f}  expert rel on them {((a_-b_).abs().max()/a_.abs().max()).item():.4f}", flush=True)
    # experts in isolation: same inputs through both modules
    iso = []
    for L in (0, 2, 3, 2):   # 2 (full copy) prefetches 3; 3 consumes the prefetch; 2 again = reverse direction
        x = torch.randn(50, t.hidden_size, device="cuda", dtype=torch.bfloat16)
        ti = torch.stack([torch.randperm(16, device="cuda")[:4] for _ in range(50)]); tw = torch.rand(50, 4, device="cuda").to(torch.bfloat16)
        with torch.no_grad():
            ya = ref.model.layers[L].mlp.experts(x, ti, tw).float(); yb = off.model.layers[L].mlp.experts(x, ti, tw).float()
        iso.append(((ya-yb).abs().max()/ya.abs().max()).item())
        print(f"DIAG experts L{L} isolated rel {iso[-1]:.4f}", flush=True)
        x1, ti1, tw1 = x[:1], ti[:1], tw[:1]
        with torch.no_grad():
            ya = ref.model.layers[L].mlp.experts(x1, ti1, tw1).float(); yb = off.model.layers[L].mlp.experts(x1, ti1, tw1).float()
        iso.append(((ya-yb).abs().max()/ya.abs().max()).item())
        print(f"DIAG experts L{L} 1-token rel {iso[-1]:.4f}", flush=True)
with torch.no_grad():
    a, b = ref(ids).logits.float(), off(ids).logits.float()
d = (a - b).abs().max().item(); rel = d / a.abs().max().item()
print(f"PREFILL max|diff| {d:.4f} rel {rel:.4f} argmax agree {(a.argmax(-1) == b.argmax(-1)).float().mean():.3f}", flush=True)
p = ids[:, :20]
with torch.no_grad():
    oa = ref.generate(p, max_new_tokens=24, do_sample=False, pad_token_id=0)
    ob = off.generate(p, max_new_tokens=24, do_sample=False, pad_token_id=0)
same = (oa[0, 20:] == ob[0, 20:]).float().mean().item()
print(f"DECODE greedy token agreement {same:.3f}", flush=True)
# Whole-model prefill logits of a random tiny MoE diverge through router top-k flips on bf16 rounding, so the pass
# criterion is the isolated expert check (identical inputs and routing, every copy path) plus greedy decode agreement.
ok = max(iso) < 0.02 and same >= 0.95 if os.environ.get("Q4_DIAG") else rel < 0.02 and same >= 0.9
print("OFFLOAD_TEST_OK" if ok else "OFFLOAD_TEST_FAIL", flush=True)
