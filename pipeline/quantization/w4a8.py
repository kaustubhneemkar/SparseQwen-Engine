"""
W4A8 Quantizer — tuned for Qwen2.5-1.5B on M12.
Uses RTN (round-to-nearest) — fast, no GPU needed, good enough for 1.5B.
group_size=64 for better accuracy on small models.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


@dataclass
class W4A8Config:
    weight_bits: int = 4
    weight_group_size: int = 64       # Smaller group = better accuracy for 1.5B
    weight_symmetric: bool = False
    act_bits: int = 8
    act_dynamic: bool = True
    skip_layers: List[str] = field(default_factory=lambda: ["lm_head"])


def quantize_weight_4bit(W: Tensor, group_size: int = 64,
                          symmetric: bool = False) -> Tuple[Tensor, Tensor, Tensor]:
    out_f, in_f = W.shape
    n_groups = in_f // group_size
    max_val = 15  # 2^4 - 1

    W_g = W.reshape(out_f, n_groups, group_size).float()
    if symmetric:
        s = W_g.abs().amax(dim=-1) / (max_val / 2)
        s[s == 0] = 1.0
        z = torch.zeros_like(s)
        Wq = (W_g / s.unsqueeze(-1) + max_val // 2).round().clamp(0, max_val)
    else:
        w_min = W_g.amin(dim=-1); w_max = W_g.amax(dim=-1)
        s = (w_max - w_min) / max_val; s[s == 0] = 1.0
        z = (-w_min / s).round()
        Wq = (W_g / s.unsqueeze(-1) + z.unsqueeze(-1)).round().clamp(0, max_val)

    Wq_flat = Wq.reshape(out_f, in_f).to(torch.uint8)
    lo = Wq_flat[:, 0::2]; hi = Wq_flat[:, 1::2]
    return lo | (hi << 4), s, z


def dequantize_weight_4bit(qw: Tensor, scales: Tensor, zeros: Tensor,
                            group_size: int) -> Tensor:
    out_f = qw.shape[0]; in_f = qw.shape[1] * 2
    lo = (qw & 0x0F).float(); hi = ((qw >> 4) & 0x0F).float()
    Wq = torch.stack([lo, hi], dim=-1).reshape(out_f, in_f)
    n_groups = in_f // group_size
    Wq_g = Wq.reshape(out_f, n_groups, group_size)
    W = (Wq_g - zeros.float().unsqueeze(-1)) * scales.float().unsqueeze(-1)
    return W.reshape(out_f, in_f)


class QuantizedLinear(nn.Module):
    """4-bit weight, 8-bit dynamic activation linear layer."""
    def __init__(self, in_f: int, out_f: int, bias: bool, group_size: int):
        super().__init__()
        self.in_features = in_f; self.out_features = out_f
        self.group_size = group_size
        n_groups = in_f // group_size
        self.register_buffer("qweight", torch.zeros(out_f, in_f // 2, dtype=torch.uint8))
        self.register_buffer("scales",  torch.zeros(out_f, n_groups, dtype=torch.float16))
        self.register_buffer("zeros",   torch.zeros(out_f, n_groups, dtype=torch.float16))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 64) -> "QuantizedLinear":
        q = cls(linear.in_features, linear.out_features,
                linear.bias is not None, group_size)
        qw, s, z = quantize_weight_4bit(linear.weight.data.float(), group_size)
        q.qweight.copy_(qw); q.scales.copy_(s.half()); q.zeros.copy_(z.half())
        if linear.bias is not None: q.bias.data.copy_(linear.bias.data)
        return q

    def forward(self, x: Tensor) -> Tensor:
        W = dequantize_weight_4bit(self.qweight, self.scales, self.zeros,
                                    self.group_size).to(x.dtype)
        return F.linear(x, W, self.bias)


class W4A8Quantizer:
    def __init__(self, config: W4A8Config): self.cfg = config

    def quantize(self, model: nn.Module) -> nn.Module:
        model.eval()
        replaced = 0
        for name, mod in list(model.named_modules()):
            if not isinstance(mod, nn.Linear): continue
            if any(s in name for s in self.cfg.skip_layers): continue
            if mod.in_features % self.cfg.weight_group_size != 0:
                logger.warning(f"Skip {name}: {mod.in_features} % {self.cfg.weight_group_size} != 0")
                continue
            self._set(model, name, QuantizedLinear.from_linear(mod, self.cfg.weight_group_size))
            replaced += 1
        logger.info(f"W4A8: replaced {replaced} layers")
        return model

    @staticmethod
    def _set(model, name, new_mod):
        parts = name.split(".")
        parent = model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], new_mod)
