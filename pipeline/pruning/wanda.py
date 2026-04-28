"""
Wanda Pruner — 2:4 Structured Sparsity
Tuned for Qwen2.5-1.5B on Samsung Galaxy M12.

Key differences from 8B version:
  - Reduced calibration samples (64 vs 128) — sufficient for 1.5B
  - Shorter seqlen (512 vs 2048) — saves memory during pruning
  - Layerwise processing always enabled — 6 GB RAM constraint
"""
from __future__ import annotations

import gc
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

import torch
import torch.nn as nn
from torch import Tensor
from transformers import PreTrainedModel

logger = logging.getLogger(__name__)


@dataclass
class WandaConfig:
    sparsity_ratio: float = 0.5
    sparsity_type: str = "2:4"          # "2:4" | "unstructured"
    calibration_samples: int = 64        # M12-tuned: 64 sufficient for 1.5B
    seqlen: int = 512                    # M12-tuned: shorter = less RAM
    prune_n: int = 2
    prune_m: int = 4
    skip_layers: List[str] = field(default_factory=lambda: ["lm_head"])


class ActivationCollector:
    """Accumulates running L2-norm of input activations (memory-efficient)."""
    def __init__(self):
        self.nsamples: int = 0
        self.scaler_row: Optional[Tensor] = None

    def add_batch(self, inp: Tensor) -> None:
        if inp.ndim == 3:
            inp = inp.reshape(-1, inp.shape[-1])
        if inp.dtype != torch.float32:
            inp = inp.float()
        batch = inp.shape[0]
        if self.scaler_row is None:
            self.scaler_row = torch.zeros(inp.shape[1], device=inp.device)
        self.scaler_row *= self.nsamples / (self.nsamples + batch)
        self.scaler_row += torch.sum(inp ** 2, dim=0) / (self.nsamples + batch)
        self.nsamples += batch

    @property
    def norm(self) -> Tensor:
        if self.scaler_row is None:
            raise RuntimeError("No activations collected.")
        return torch.sqrt(self.scaler_row.clamp(min=0))


class WandaPruner:
    """
    Wanda pruning with 2:4 sparsity, tuned for Qwen2.5-1.5B on M12.
    Always uses layerwise processing to stay within 2.6 GB RAM budget.
    """
    def __init__(self, config: WandaConfig):
        self.cfg = config

    def prune(self, model: PreTrainedModel, calibration_loader: Iterator,
              device: str = "cpu") -> PreTrainedModel:
        """Main entry — prune model in-place, return pruned model."""
        # M12 has no GPU; default to CPU
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
            logger.info("CUDA not available — using CPU (expected for M12)")

        model.eval()
        logger.info(f"Wanda pruning | model on {device} | sparsity={self.cfg.sparsity_ratio}")

        layers = self._get_transformer_layers(model)
        logger.info(f"Found {len(layers)} transformer layers")

        # cached_inputs: List of (hidden_state_cpu, kwargs_cpu) tuples
        cached_inputs = self._cache_first_layer_inputs(model, calibration_loader, device)

        for idx, layer in enumerate(layers):
            logger.info(f"  Layer {idx+1}/{len(layers)}...")
            layer = layer.to(device)
            collectors = self._collect_layer_activations(layer, cached_inputs, device)

            for name, module in layer.named_modules():
                if not isinstance(module, nn.Linear): continue
                if any(s in name for s in self.cfg.skip_layers): continue
                if name not in collectors: continue
                self._prune_linear(name, module, collectors[name])

            # Propagate inputs through pruned layer for next iteration
            with torch.no_grad():
                new_inputs = []
                for hidden, kw in cached_inputs:
                    kw_dev = {k: v.to(device) if isinstance(v, Tensor) else v
                              for k, v in kw.items()}
                    out = layer(hidden.to(device), **kw_dev)
                    new_hidden = (out[0] if isinstance(out, tuple) else out).cpu()
                    new_inputs.append((new_hidden, kw))   # reuse same position kwargs
                cached_inputs = new_inputs

            layer.cpu()
            gc.collect()

        self._log_sparsity(model)
        return model

    def _cache_first_layer_inputs(self, model, loader, device) -> List[Any]:
        """Hook on first transformer layer to capture its inputs + kwargs.

        Returns List of (hidden_state_cpu, kwargs_cpu) tuples so that
        position_ids / attention_mask are preserved for later layer calls.
        """
        cached: List[Any] = []
        layers = self._get_transformer_layers(model)

        class _Stop(Exception): pass

        def _hook(mod, args, kwargs, out):
            # args[0] is the hidden state; kwargs carries position_ids etc.
            hidden = args[0].detach().cpu()
            kw_cpu = {k: (v.detach().cpu() if isinstance(v, Tensor) else v)
                      for k, v in kwargs.items()}
            cached.append((hidden, kw_cpu))
            if len(cached) >= self.cfg.calibration_samples:
                raise _Stop()

        h = layers[0].register_forward_hook(_hook, with_kwargs=True)
        try:
            with torch.no_grad():
                for batch in loader:
                    try:
                        model(**{k: v.to(device) for k, v in batch.items()})
                    except _Stop:
                        break
        finally:
            h.remove()

        logger.info(f"Cached {len(cached)} calibration inputs")
        return cached

    def _collect_layer_activations(self, layer, inputs, device) -> Dict[str, ActivationCollector]:
        collectors: Dict[str, ActivationCollector] = {}
        handles = []
        for name, mod in layer.named_modules():
            if not isinstance(mod, nn.Linear): continue
            col = ActivationCollector()
            collectors[name] = col
            def _make(c):
                def _h(m, i, o): c.add_batch(i[0].detach())
                return _h
            handles.append(mod.register_forward_hook(_make(col)))
        with torch.no_grad():
            for hidden, kw in inputs:
                kw_dev = {k: v.to(device) if isinstance(v, Tensor) else v
                          for k, v in kw.items()}
                layer(hidden.to(device), **kw_dev)
        for h in handles: h.remove()
        return collectors

    def _prune_linear(self, name: str, module: nn.Linear, col: ActivationCollector) -> None:
        W = module.weight.data.float()
        norms = col.norm.to(W.device)
        scores = W.abs() * norms.unsqueeze(0)

        if self.cfg.sparsity_type == "2:4":
            mask = self._nm_mask(scores, self.cfg.prune_n, self.cfg.prune_m)
        else:
            threshold = torch.quantile(scores.flatten(), self.cfg.sparsity_ratio)
            mask = (scores >= threshold).float()

        module.weight.data = (W * mask).to(module.weight.dtype)
        sp = 1.0 - mask.float().mean().item()
        logger.debug(f"    [{name}] sparsity={sp:.3f}")

    @staticmethod
    def _nm_mask(scores: Tensor, n: int, m: int) -> Tensor:
        out, inp = scores.shape
        pad = (m - inp % m) % m
        if pad: scores = torch.nn.functional.pad(scores, (0, pad))
        grouped = scores.reshape(out, -1, m)
        _, topk = torch.topk(grouped, n, dim=-1)
        mask = torch.zeros_like(grouped)
        mask.scatter_(-1, topk, 1.0)
        mask = mask.reshape(out, -1)
        return mask[:, :inp] if pad else mask

    @staticmethod
    def _get_transformer_layers(model) -> nn.ModuleList:
        for path in ["model.layers", "transformer.h", "model.decoder.layers",
                     "model.model.layers"]:
            obj = model
            try:
                for p in path.split("."): obj = getattr(obj, p)
                if isinstance(obj, nn.ModuleList): return obj
            except AttributeError: continue
        raise RuntimeError("Cannot find transformer layers. "
                           "Override _get_transformer_layers for this architecture.")

    def _log_sparsity(self, model) -> None:
        total = zeros = 0
        for m in model.modules():
            if isinstance(m, nn.Linear):
                total += m.weight.numel()
                zeros += (m.weight.data == 0).sum().item()
        logger.info(f"Final sparsity: {zeros/total*100:.2f}% ({zeros:,}/{total:,})")
