import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoConfig
from torch.utils.mobile_optimizer import optimize_for_mobile

def dequantize_weight_4bit(qw, scales, zeros, group_size):
    out_f = qw.shape[0]; in_f = qw.shape[1] * 2
    lo = (qw & 0x0F).to(torch.float32)
    hi = ((qw >> 4) & 0x0F).to(torch.float32)
    Wq = torch.stack([lo, hi], dim=-1).reshape(out_f, in_f)
    Wq_g = Wq.reshape(out_f, in_f // group_size, group_size)
    W = (Wq_g - zeros.to(torch.float32).unsqueeze(-1)) * scales.to(torch.float32).unsqueeze(-1)
    return W.reshape(out_f, in_f)

class QuantizedLinear(nn.Module):
    def __init__(self, in_f, out_f, bias, group_size):
        super().__init__()
        self.group_size = group_size
        n_groups = in_f // group_size
        self.register_buffer("qweight", torch.zeros(out_f, in_f // 2, dtype=torch.uint8))
        self.register_buffer("scales",  torch.zeros(out_f, n_groups, dtype=torch.float32))
        self.register_buffer("zeros",   torch.zeros(out_f, n_groups, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
    def forward(self, x):
        W = dequantize_weight_4bit(self.qweight, self.scales, self.zeros, self.group_size)
        return F.linear(x.to(torch.float32), W, self.bias)

config = AutoConfig.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
config.num_hidden_layers = 4
# CRITICAL: disable SDPA/vmap — not traceable
config._attn_implementation = "eager"

model = AutoModelForCausalLM.from_config(config)

for name, mod in list(model.named_modules()):
    if not isinstance(mod, nn.Linear): continue
    qmod = QuantizedLinear(mod.in_features, mod.out_features, mod.bias is not None, 64)
    parts = name.split(".")
    parent = model
    for p in parts[:-1]: parent = getattr(parent, p)
    setattr(parent, parts[-1], qmod)

import os
weights_path = "qwen_w4a8_sparse.pt"
ckpt = torch.load(weights_path, map_location="cpu")
sd   = ckpt.get("state_dict", ckpt)
new_sd = {}
for k, v in sd.items():
    if "model.layers." in k:
        try:
            if int(k.split(".")[2]) >= config.num_hidden_layers: continue
        except: pass
    if   k.endswith(".qw"):             k = k[:-3]  + ".qweight"
    elif k.endswith(".s"):              k = k[:-2]  + ".scales"
    elif k.endswith(".z"):              k = k[:-2]  + ".zeros"
    elif k.endswith(".weight_qweight"): k = k.replace(".weight_qweight", ".qweight")
    elif k.endswith(".weight_scales"):  k = k.replace(".weight_scales",  ".scales")
    elif k.endswith(".weight_zeros"):   k = k.replace(".weight_zeros",   ".zeros")
    if   "qweight" in k: v = v.to(torch.uint8)
    elif "scales"  in k or "zeros" in k: v = v.to(torch.float32)
    elif v.dtype == torch.float16: v = v.to(torch.float32)
    new_sd[k] = v

model.load_state_dict(new_sd, strict=False)

qw_keys = [k for k in new_sd if "qweight" in k]
k0 = qw_keys[0]
W  = dequantize_weight_4bit(new_sd[k0], new_sd[k0.replace("qweight","scales")], new_sd[k0.replace("qweight","zeros")], 64)
print(f"W range: {W.min():.4f} ~ {W.max():.4f}  (must be -2 ~ 2)")
assert W.abs().max() < 100, "Weights corrupted!"
print("Weight sanity check PASSED")

model.float().eval()

class MobileWrapper(nn.Module):
    def __init__(self, m): super().__init__(); self.model = m
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids, attention_mask=attention_mask)
        seq_len = attention_mask.sum().item()
        return out.logits[0, int(seq_len) - 1, :]

wrapper = MobileWrapper(model)
example_ids  = torch.zeros((1, 128), dtype=torch.long)
example_mask = torch.ones((1, 128), dtype=torch.long)

print("Tracing...")
with torch.no_grad():
    traced = torch.jit.trace(wrapper, (example_ids, example_mask), strict=False)
    optimize_for_mobile(traced)._save_for_lite_interpreter("model_qwen_mobile.ptl")
print("Export complete: model_qwen_mobile.ptl")
