"""ExecuTorch .pte exporter — XNNPACK backend only (no QNN on Exynos 850)."""
from __future__ import annotations
import logging, os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


@dataclass
class ExportConfig:
    backend: str = "xnnpack"
    max_seq_length: int = 256          # M12: 256 max to save RAM
    use_kv_cache: bool = True
    output_dir: str = "./artifacts"
    model_filename: str = "qwen_w4a8_sparse.pte"
    tokenizer_filename: str = "tokenizer.json"


class ExecuTorchExporter:
    def __init__(self, config: ExportConfig):
        self.cfg = config
        os.makedirs(config.output_dir, exist_ok=True)

    def export(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer) -> Path:
        pte_path = Path(self.cfg.output_dir) / self.cfg.model_filename
        tok_path = Path(self.cfg.output_dir) / self.cfg.tokenizer_filename

        # Save tokenizer
        tokenizer.save_pretrained(str(Path(self.cfg.output_dir)))
        logger.info(f"Tokenizer saved to {tok_path.parent}")

        # Try ExecuTorch export
        try:
            self._export_executorch(model, pte_path)
        except ImportError:
            logger.warning("ExecuTorch not installed — saving PyTorch checkpoint instead.")
            self._export_checkpoint(model, pte_path)

        logger.info(f"Export complete → {pte_path}")
        return pte_path

    def _export_executorch(self, model, pte_path):
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
        from executorch.exir import EdgeCompileConfig, to_edge

        model.eval()
        cfg = model.config
        n_layers = cfg.num_hidden_layers
        n_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        head_dim = cfg.hidden_size // cfg.num_attention_heads

        # Example inputs for tracing
        input_ids = torch.zeros((1, 1), dtype=torch.long)
        input_pos = torch.tensor([0], dtype=torch.long)
        k_caches = [torch.zeros(1, n_heads, self.cfg.max_seq_length - 1, head_dim)
                    for _ in range(n_layers)]
        v_caches = [torch.zeros(1, n_heads, self.cfg.max_seq_length - 1, head_dim)
                    for _ in range(n_layers)]

        with torch.no_grad():
            ep = torch.export.export(model,
                args=(input_ids, input_pos, *k_caches, *v_caches), strict=False)

        edge = to_edge(ep, compile_config=EdgeCompileConfig(_check_ir_validity=False))
        edge = edge.to_backend(XnnpackPartitioner())
        prog = edge.to_executorch()

        with open(pte_path, "wb") as f:
            prog.write_to_file(f)
        logger.info(f".pte written: {pte_path.stat().st_size / 1e6:.1f} MB")

    def _export_checkpoint(self, model, pte_path):
        """Fallback: save state dict when ExecuTorch not installed."""
        ckpt = {"state_dict": model.state_dict(), "config": model.config.to_dict(),
                "export_config": {"backend": self.cfg.backend,
                                  "max_seq_length": self.cfg.max_seq_length}}
        pt_path = pte_path.with_suffix(".pt")
        torch.save(ckpt, pt_path)
        logger.info(f"Checkpoint saved → {pt_path} "
                    f"({pt_path.stat().st_size / 1e6:.0f} MB)\n"
                    "Install ExecuTorch for a proper .pte file.")
