"""Calibration data loader — M12 tuned (wikitext2, 64 samples, seqlen 512)."""
from __future__ import annotations
import random, logging
from typing import Iterator, Dict, List
import torch
from transformers import PreTrainedTokenizer
from datasets import load_dataset

logger = logging.getLogger(__name__)

class CalibrationDataLoader:
    def __init__(self, tokenizer: PreTrainedTokenizer, dataset: str = "wikitext2",
                 num_samples: int = 64, seqlen: int = 512, seed: int = 42):
        self.tokenizer = tokenizer
        self.seqlen = seqlen
        self._samples: List[Dict] = []
        random.seed(seed)

        if dataset == "wikitext2":
            raw = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
            texts = [t for t in raw["text"] if len(t.strip()) > 100]
        elif dataset == "c4":
            raw = load_dataset("allenai/c4", "en", split="train", streaming=True)
            texts = [item["text"] for _, item in zip(range(2000), raw)]
        else:
            raise ValueError(f"Unknown dataset: {dataset}")

        all_ids: List[int] = []
        for t in texts:
            all_ids.extend(tokenizer.encode(t, add_special_tokens=False))
            if len(all_ids) > num_samples * seqlen * 2: break

        for _ in range(num_samples):
            start = random.randint(0, max(0, len(all_ids) - seqlen - 1))
            chunk = all_ids[start:start + seqlen]
            if len(chunk) < seqlen:
                chunk += [tokenizer.eos_token_id] * (seqlen - len(chunk))
            ids = torch.tensor(chunk, dtype=torch.long).unsqueeze(0)
            self._samples.append({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

        logger.info(f"Calibration: {len(self._samples)} samples, seqlen={seqlen}")

    def __iter__(self) -> Iterator[Dict]: return iter(self._samples)
    def __len__(self) -> int: return len(self._samples)
