"""flash-linear-attention gated delta rule: fwd+bwd on GPU vs the transformers torch reference (catches #640 and kernel-load errors)."""
import torch, sys
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
torch.manual_seed(0)
B, T, H, K, V = 1, 512, 4, 64, 64
def mk():
    q = torch.randn(B, T, H, K, device="cuda", dtype=torch.float32); k = torch.randn(B, T, H, K, device="cuda", dtype=torch.float32)
    v = torch.randn(B, T, H, V, device="cuda", dtype=torch.float32)
    g = -torch.rand(B, T, H, device="cuda", dtype=torch.float32) * 0.5; beta = torch.rand(B, T, H, device="cuda", dtype=torch.float32)
    q = torch.nn.functional.normalize(q, dim=-1); k = torch.nn.functional.normalize(k, dim=-1)
    return [x.requires_grad_() for x in (q, k, v, g, beta)]
xs = mk(); ys = [x.detach().clone().bfloat16().requires_grad_() for x in xs]
o_ref, _ = torch_chunk_gated_delta_rule(*xs, use_qk_l2norm_in_kernel=False); o_ref.float().sum().backward()
o, _ = chunk_gated_delta_rule(*ys, use_qk_l2norm_in_kernel=False); o.float().sum().backward()
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
r = {"out": rel(o, o_ref)} | {f"d{n}": rel(y.grad, x.grad) for n, x, y in zip("qkvgb", xs, ys)}
print("FLA_TEST", {k: round(v, 4) for k, v in r.items()}, flush=True)
sys.exit(0 if max(r.values()) < 0.05 else 1)
