"""Pruning utility functions."""
from __future__ import annotations
import logging
from typing import Dict, Tuple
import torch
import torch.nn as nn
from torch import Tensor

logger = logging.getLogger(__name__)


def verify_sparsity(model: nn.Module, expected: float = 0.5, tol: float = 0.05) -> bool:
    stats = compute_layer_sparsity(model)
    total = sum(s["total"] for s in stats.values())
    zeros = sum(s["zero"]  for s in stats.values())
    if total == 0: return False
    actual = zeros / total
    ok = abs(actual - expected) <= tol
    logger.info(f"Sparsity check {'PASS' if ok else 'FAIL'}: "
                f"expected={expected:.2f}, actual={actual:.4f}")
    return ok


def compute_layer_sparsity(model: nn.Module) -> Dict[str, Dict]:
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            t = m.weight.numel()
            z = (m.weight.data == 0).sum().item()
            out[name] = {"total": t, "zero": z, "sparsity": z / t,
                         "shape": tuple(m.weight.shape)}
    return out


def apply_2_4_sparsity_mask(weight: Tensor, n: int = 2, m: int = 4) -> Tensor:
    """Force weight into strict 2:4 sparsity in-place."""
    orig = weight.shape
    w = weight.view(-1, m)
    _, idx = torch.topk(w.abs(), n, dim=1)
    mask = torch.zeros_like(w)
    mask.scatter_(1, idx, 1.0)
    weight.data.copy_((w * mask).view(orig))
    return weight


def print_sparsity_report(model: nn.Module) -> None:
    stats = compute_layer_sparsity(model)
    total_p = zeros_p = 0
    print(f"\n{'Layer':<55} {'Shape':<18} {'Sparsity':>10}")
    print("-" * 85)
    for name, s in stats.items():
        print(f"{name:<55} {str(s['shape']):<18} {s['sparsity']*100:>9.1f}%")
        total_p += s["total"]; zeros_p += s["zero"]
    print("-" * 85)
    print(f"{'TOTAL':<55} {'':<18} {zeros_p/total_p*100:>9.1f}%")
    mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6
    print(f"Model size: {mb:.0f} MB | Params: {total_p:,}\n")


def model_size_mb(model: nn.Module) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6
