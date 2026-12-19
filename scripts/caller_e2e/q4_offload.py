"""Run Qwen4-35B-A3B on one 24 GB GPU from the layout q4_convert.py writes.

Where the weights live:
  dense weights (attention, linear attention, shared experts, routers, hyper-connections, embeddings, lm_head)
      -> GPU, bf16 (~5.7 GB)
  routed experts (NF4, ~17 GB)
      -> the first `resident` MoE layers on the GPU; the rest in pinned CPU RAM, copied to the GPU per layer when used.
         Few tokens (decode): only the experts the router picked are copied. Many tokens (prefill / training): the
         whole layer is copied, and the next offloaded layer is prefetched on a side stream while this one computes.
  n-gram table (layer 1, 20.5B rows x 128, int8, ~21 GB)
      -> memory-mapped from disk; only the 16 rows each token hashes to are read.

  from q4_offload import load_q4
  model, tok = load_q4(r"D:\\t2a\\q4\\Qwen4-35B-A3B-offload", resident="auto")
"""
import glob, json, os, time
import numpy as np, torch, torch.nn as nn
import bitsandbytes.functional as BF
from bitsandbytes.functional import QuantState
from safetensors import safe_open
from safetensors.torch import load_file

CHUNK = 64  # experts dequantized at once (64 experts x (2048x1024 + 2048x512) bf16 = 0.4 GB transient)


class ExpertStore:
    """Packed NF4 experts for every MoE layer; resident layers on cuda, the rest pinned on the CPU."""

    def __init__(self, root, n_layers, resident, device="cuda"):
        self.dev = torch.device(device); self.code = BF.get_4bit_type("nf4", device=self.dev)
        self.layers, self.shape = {}, {}
        for L in range(n_layers):
            d = {}
            for name in ("gate_up", "down"):
                p = os.path.join(root, "experts", f"L{L:02d}.{name}.safetensors")
                with safe_open(p, "pt") as f:
                    self.shape[name] = tuple(json.loads(f.metadata()["shape"])[1:])
                    q, a = f.get_tensor("q"), f.get_tensor("absmax")
                if L < resident: q, a = q.to(self.dev), a.to(self.dev)
                else:
                    try: q, a = q.pin_memory(), a.pin_memory()
                    except RuntimeError: pass  # pinned pool exhausted: pageable copies still work, just slower
                d[name] = (q, a)
            self.layers[L] = d
        self.resident = resident
        self.stream = torch.cuda.Stream(self.dev)
        self.prefetched = {}  # at most one layer: L -> dict on GPU, filled on self.stream
        self.last_L, self.n_layers = -1, n_layers
        self.stage = {}  # name -> GPU (q, absmax) staging buffers for decode copies

    def _copy_layer(self, L):
        return {n: (q.to(self.dev, non_blocking=True), a.to(self.dev, non_blocking=True)) for n, (q, a) in self.layers[L].items()}

    def prefetch_after(self, L):
        """Start copying the offloaded layer that will run after L: L+1 in a forward pass, L-1 while backward recomputes
        layers in reverse (gradient checkpointing). Keeps at most one prefetched layer on the GPU."""
        step = -1 if L < self.last_L else 1
        self.last_L = L
        nxt = L + step
        if not (self.resident <= nxt < self.n_layers) or nxt in self.prefetched: return
        self.prefetched.clear()  # a stale prefetch (direction changed): blocks were allocated on self.stream, safe to drop
        with torch.cuda.stream(self.stream): self.prefetched[nxt] = self._copy_layer(nxt)

    def get(self, L, hit, full):
        """Packed (q, absmax) for experts `hit` (sorted 1-D cuda LongTensor) of layer L, on the GPU."""
        if L < self.resident:
            return {n: (q.index_select(0, hit), a.index_select(0, hit)) for n, (q, a) in self.layers[L].items()}
        if L in self.prefetched:
            cur = torch.cuda.current_stream(); cur.wait_stream(self.stream); d = self.prefetched.pop(L)
            for q, a in d.values(): q.record_stream(cur); a.record_stream(cur)  # freed blocks must not be reused early
            return {n: (q.index_select(0, hit), a.index_select(0, hit)) for n, (q, a) in d.items()}
        if full:
            d = self._copy_layer(L)
            return {n: (q.index_select(0, hit), a.index_select(0, hit)) for n, (q, a) in d.items()}
        # Decode: copy each hit expert's row straight from pinned RAM into a reusable GPU buffer. Any CPU-side gather
        # (index_select, row copy_, or a fresh pin_memory()) measured ~150 ms per tensor on the Windows box; per-row
        # async H2D copies take ~0.3 ms. The copies and the compute that reads them share the current stream, so the
        # buffer is safe to overwrite at the next layer.
        rows = hit.tolist(); n = len(rows); out = {}
        for name, (q, a) in self.layers[L].items():
            gq, ga = self._staging(name, q, a)
            for i, e in enumerate(rows):
                gq[i].copy_(q[e], non_blocking=True); ga[i].copy_(a[e], non_blocking=True)
            out[name] = (gq[:n], ga[:n])
        return out

    def _staging(self, name, q, a):
        if name not in self.stage:
            rows = q.shape[0] // 4 + 1  # get() takes this path only when hit <= E // 4
            self.stage[name] = tuple(torch.empty((rows, *t.shape[1:]), dtype=t.dtype, device=self.dev) for t in (q, a))
        return self.stage[name]

    def dequant(self, q, a, shape):
        n = q.shape[0]
        st = QuantState(absmax=a.reshape(-1).float(), shape=torch.Size([n, *shape]), code=self.code, blocksize=64,
                        quant_type="nf4", dtype=torch.bfloat16)
        return BF.dequantize_4bit(q.reshape(-1, 1), st)


class OffloadedExperts(nn.Module):
    """Drop-in for Qwen4MoeTextExperts.forward(hidden_states, top_k_index, top_k_weights)."""

    def __init__(self, store, L, num_experts, act_fn):
        super().__init__()
        self.store, self.L, self.E, self.act_fn = store, L, num_experts, act_fn

    def forward(self, hidden_states, top_k_index, top_k_weights):
        T, K = top_k_index.shape
        flat = top_k_index.reshape(-1)
        counts = torch.bincount(flat, minlength=self.E)
        hit = counts.nonzero().squeeze(-1)
        full = hit.numel() > self.E // 4
        packed = self.store.get(self.L, hit, full)  # first: pops this layer's prefetch if there is one
        if full: self.store.prefetch_after(self.L)  # then overlap the next layer's copy with this layer's compute
        else: self.store.last_L = self.L
        order = torch.argsort(flat, stable=True)
        tok = order // K
        w = top_k_weights.reshape(-1)[order]
        sizes = counts[hit].tolist()
        out = torch.zeros_like(hidden_states)
        gq, ga = packed["gate_up"]; dq, da = packed["down"]
        start = 0
        for c0 in range(0, len(sizes), CHUNK):
            c1 = min(c0 + CHUNK, len(sizes))
            Wgu = self.store.dequant(gq[c0:c1], ga[c0:c1], self.store.shape["gate_up"])
            Wdn = self.store.dequant(dq[c0:c1], da[c0:c1], self.store.shape["down"])
            for j in range(c1 - c0):
                n = sizes[c0 + j]
                if n == 0: continue
                ti = tok[start:start + n]
                x = hidden_states.index_select(0, ti)
                g, u = nn.functional.linear(x, Wgu[j]).chunk(2, dim=-1)
                y = nn.functional.linear(self.act_fn(g) * u, Wdn[j]) * w[start:start + n, None]
                out.index_add_(0, ti, y.to(out.dtype))
                start += n
            del Wgu, Wdn
        return out


class _CPU:  # what Qwen4MoeTextNGramEmbedding reads as `self.ngram_embedding.weight.device`
    device = torch.device("cpu")


class MemmapNGram(nn.Module):
    """int8 n-gram table on disk (np.memmap); returns bf16 rows for the requested ids."""

    def __init__(self, root):
        super().__init__()
        qs = sorted(glob.glob(os.path.join(root, "ngram", "shard_*.q.npy")))
        self.q = [np.load(p, mmap_mode="r") for p in qs]
        self.s = [np.load(p.replace(".q.npy", ".s.npy"), mmap_mode="r") for p in qs]
        self.rows = self.q[0].shape[0]; self.dim = self.q[0].shape[1]

    @property
    def weight(self): return _CPU

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        sh, loc = np.divmod(flat, self.rows)
        out = np.empty((flat.size, self.dim), dtype=np.float32)
        for u in np.unique(sh):
            m = sh == u; r = loc[m]
            out[m] = self.q[u][r].astype(np.float32) * self.s[u][r].astype(np.float32)[:, None]
        return torch.from_numpy(out).to(torch.bfloat16).view(*ids.shape, self.dim)


def load_q4(root, resident="auto", headroom_gb=6.0, device="cuda"):
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(root); tcfg = getattr(cfg, "text_config", cfg)
    tcfg._attn_implementation = "sdpa"
    old = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"): model = M.Qwen4MoeForCausalLM(tcfg)
    torch.set_default_dtype(old)
    ng = MemmapNGram(root)
    for layer in model.model.layers:
        if layer.ple is not None: layer.ple.ple_embedding.ngram_embedding = ng
        layer.mlp.experts = nn.Identity()  # placeholder so to_empty does not allocate 32B expert params
    model.to_empty(device=device)
    sd = {}
    for p in sorted(glob.glob(os.path.join(root, "rest", "*.safetensors"))): sd.update(load_file(p, device=device))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "ngram_embedding" not in k]
    assert not missing and not unexpected, (missing[:10], unexpected[:10])
    del sd
    model.model.rotary_emb = M.Qwen4MoeTextRotaryEmbedding(config=tcfg).to(device)
    n_layers = len(model.model.layers)
    if resident == "auto":
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(device)[0] / 1e9
        per = os.path.getsize(os.path.join(root, "experts", "L00.gate_up.safetensors")) / 1e9 + \
              os.path.getsize(os.path.join(root, "experts", "L00.down.safetensors")) / 1e9
        resident = max(0, min(n_layers, int((free - headroom_gb) / per)))
    store = ExpertStore(root, n_layers, int(resident), device)
    act = M.ACT2FN[tcfg.hidden_act]
    for L, layer in enumerate(model.model.layers):
        layer.mlp.experts = OffloadedExperts(store, L, tcfg.num_experts, act)
    model.eval(); model.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(os.path.join(root, "tokenizer-compat"))
    print(f"Q4_LOADED resident {store.resident}/{n_layers} expert layers on GPU, gpu {torch.cuda.memory_allocated()/2**30:.1f} GiB, "
          f"{time.time()-t0:.0f}s", flush=True)
    return model, tok


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else r"D:\t2a\q4\Qwen4-35B-A3B-offload"
    model, tok = load_q4(root)
    text = ("The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the "
            "engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.")
    ids = tok(text, return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        t0 = time.time(); loss = model(ids, labels=ids).loss.item()
    print(f"SANITY_LOSS {loss:.3f} ppl {np.exp(loss):.2f} ({ids.shape[1]} tok, {time.time()-t0:.1f}s)", flush=True)
    msgs = [{"role": "user", "content": "In one sentence, what is the capital of Japan?"}]
    try: p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError: p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    t0 = time.time()
    with torch.no_grad(): o = model.generate(ids, max_new_tokens=40, do_sample=False)
    n = o.shape[1] - ids.shape[1]
    print("SANITY_GEN", repr(tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)), f"{n/(time.time()-t0):.1f} tok/s",
          f"peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
